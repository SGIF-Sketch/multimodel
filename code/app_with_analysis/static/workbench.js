'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    catalog: null, dataset: null, revision: 0, running: false, uploading: false,
    jobId: null, jobRevision: null, pollTimer: null, polling: false,
    currentModels: [], historyModels: [], selectedModel: null,
    prediction: null, predictionCsv: null, modelRequest: 0,
  };
  const labels = {
    accuracy: '准确率', balanced_accuracy: '平衡准确率', macro_f1: 'Macro-F1',
    f1_macro: 'Macro-F1', weighted_f1: '加权 F1', f1_weighted: '加权 F1',
    precision: '精确率', recall: '召回率', precision_macro: '平均精确率', recall_macro: '平均召回率', roc_auc: 'ROC-AUC', auc: 'AUC',
    mae: 'MAE', rmse: 'RMSE', mse: 'MSE', r2: 'R²', ece: '概率校准误差',
  };
  const statusLabels = { queued: '任务排队中', preparing: '准备训练数据', training: '正在训练', evaluating: '正在评估', completed: '训练已完成', failed: '训练失败', interrupted: '训练已中断' };
  const terminal = new Set(['completed', 'failed', 'interrupted']);

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined && text !== null) node.textContent = String(text);
    if (className) node.className = className;
    return node;
  }
  function notice(message, kind = '') {
    const node = $('global-notice');
    node.textContent = message || '';
    node.className = `notice ${kind}`;
    node.hidden = !message;
  }
  async function api(path, options = {}) {
    const response = await fetch(`/api/workbench${path}`, { credentials: 'same-origin', ...options });
    let data;
    try { data = await response.json(); } catch (_) { throw new Error(`服务未返回有效结果（HTTP ${response.status}）。请检查后台是否运行。`); }
    if (!response.ok) {
      const detail = typeof data.error === 'string' ? data.error : (data.error?.message || data.message || `请求失败（HTTP ${response.status}）`);
      const error = new Error(detail); error.status = response.status; throw error;
    }
    return data;
  }
  function jsonOptions(data) { return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }; }
  function storage(action, value) {
    try {
      if (action === 'get') return localStorage.getItem('multimodel_workbench_job');
      if (value) localStorage.setItem('multimodel_workbench_job', value);
      else localStorage.removeItem('multimodel_workbench_job');
    } catch (_) { /* Storage is optional. */ }
    return null;
  }
  function modelId(model) { return String(model.model_id || model.id || ''); }
  function formatDate(value) {
    if (value === null || value === undefined) return '';
    const date = new Date(typeof value === 'number' ? value * 1000 : value);
    return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString('zh-CN', { hour12: false });
  }
  function formatValue(value) {
    if (value === null || value === undefined) return '—';
    if (typeof value === 'number') return Number.isFinite(value) ? (Number.isInteger(value) ? String(value) : String(Number(value.toFixed(4)))) : '—';
    if (typeof value === 'object') return JSON.stringify(value);
    return String(value);
  }
  function isNumeric(column) { return ['numeric', 'number', 'integer', 'float'].includes(column.kind) || /^(float|int|uint)/i.test(column.dtype || ''); }
  function kindLabel(column) { return isNumeric(column) ? '数值' : ['datetime', 'date', 'time'].includes(column.kind) ? '时间' : '类别 / 文本'; }
  function metricNodes(metrics) {
    const wrap = element('div', undefined, 'metric-stack');
    const entries = Object.entries(metrics || {}).filter(([, value]) => typeof value === 'number' && Number.isFinite(value));
    if (!entries.length) return element('span', '暂无指标', 'hint');
    entries.forEach(([key, value]) => wrap.append(element('span', `${labels[key] || key} ${formatValue(value)}`)));
    return wrap;
  }
  function table(container, rows, columns, maximum = 100) {
    container.replaceChildren();
    if (!rows.length) { container.append(element('p', '没有可展示的记录。', 'hint')); return; }
    const names = columns?.length ? columns.map((c) => typeof c === 'string' ? c : c.name) : [...new Set(rows.flatMap((row) => Object.keys(row)))];
    const node = element('table'); const head = element('thead'); const hr = element('tr');
    names.forEach((name) => hr.append(element('th', name))); head.append(hr); node.append(head);
    const body = element('tbody');
    rows.slice(0, maximum).forEach((row) => { const tr = element('tr'); names.forEach((name) => { const td = element('td', formatValue(row[name])); td.title = formatValue(row[name]); tr.append(td); }); body.append(tr); });
    node.append(body); container.append(node);
  }
  function algorithms() { return state.catalog?.algorithms?.[$('task-select').value] || []; }
  function checkedAlgorithms() { return [...$('algorithm-list').querySelectorAll('input:checked')].map((input) => input.value); }
  function checkedFeatures() { return [...$('feature-list').querySelectorAll('input:checked')].filter((input) => input.dataset.excluded !== 'true').map((input) => input.value); }
  function invalidateRun() {
    state.revision += 1;
    if (state.currentModels.length) notice('训练配置已改变。重新训练后可使用新的结果；原模型仍可在“历史模型”中按原输入规则使用。');
    state.currentModels = [];
    state.selectedModel = null;
    state.modelRequest += 1;
    $('results-panel').hidden = true;
    $('prediction-content').hidden = true;
    $('prediction-empty').hidden = false;
    clearPrediction();
    if (!state.running) $('job-panel').hidden = true;
    updateModelOptions('');
    updateTrainAvailability();
  }
  function updateTrainAvailability() {
    const features = checkedFeatures();
    $('feature-count').textContent = `已选择 ${features.length} 个`;
    const split = $('split-select').value;
    const needsColumn = split !== 'random' && !$('split-column').value;
    const available = !!state.dataset && !!$('target-select').value && features.length > 0 && checkedAlgorithms().length > 0 && !needsColumn;
    $('train-button').disabled = !available || state.running || state.uploading;
    $('train-help').textContent = state.running ? '训练在后台运行，完成后所有成功模型都可直接用于预测。' : available ? `将分别训练 ${checkedAlgorithms().length} 个算法，并使用留出测试集评估。` : '请选择目标、至少一个输入字段和算法，并补全划分配置。';
  }
  function setRunning(running) {
    state.running = running;
    ['dataset-file', 'upload-button', 'task-select', 'target-select', 'split-select', 'split-column', 'test-size', 'seed-input', 'deduplicate', 'n-estimators', 'max-depth', 'neighbors', 'select-features', 'clear-features'].forEach((id) => { $(id).disabled = running; });
    $('feature-list').querySelectorAll('input').forEach((input) => { input.disabled = running || input.dataset.excluded === 'true'; });
    $('algorithm-list').querySelectorAll('input').forEach((input) => { input.disabled = running; });
    updateTrainAvailability();
  }
  function renderAlgorithms() {
    const list = $('algorithm-list'); list.replaceChildren();
    algorithms().forEach((algorithm, index) => {
      const label = element('label', undefined, 'algorithm-option'); const input = element('input');
      input.type = 'checkbox'; input.value = algorithm.id; input.checked = index < 3; input.disabled = state.running;
      const copy = element('span'); copy.append(element('strong', algorithm.label), element('small', algorithm.description || '选择后会独立训练和评估。'));
      label.append(input, copy); list.append(label);
      input.addEventListener('change', invalidateRun);
    });
    updateTrainAvailability();
  }
  function renderFeatures() {
    $('feature-list').replaceChildren();
    const suggestions = new Set(state.dataset.suggested_features || []);
    state.dataset.columns.forEach((column) => {
      const label = element('label', undefined, 'feature-option'); const input = element('input'); input.type = 'checkbox'; input.value = column.name;
      input.checked = suggestions.size ? suggestions.has(column.name) : isNumeric(column);
      const copy = element('span'); copy.append(element('strong', column.name), element('small', `${kindLabel(column)} · 缺失 ${column.missing ?? 0} · 不同值 ${column.unique ?? '—'}`));
      label.append(input, copy); $('feature-list').append(label); input.addEventListener('change', invalidateRun);
    });
    updateExcludedFeatures();
  }
  function updateExcludedFeatures() {
    const excluded = new Set([$('target-select').value, $('split-select').value !== 'random' ? $('split-column').value : ''].filter(Boolean));
    $('feature-list').querySelectorAll('input').forEach((input) => {
      const blocked = excluded.has(input.value); input.dataset.excluded = String(blocked); input.disabled = blocked || state.running;
      if (blocked) input.checked = false;
      input.closest('label').classList.toggle('disabled', blocked);
      input.closest('label').title = blocked ? '目标字段和划分字段不能同时作为模型输入。' : '';
    });
    updateTrainAvailability();
  }
  function renderDataset(data) {
    state.dataset = data;
    $('dataset-empty').hidden = true; $('dataset-content').hidden = false;
    const missing = data.columns.reduce((sum, column) => sum + Number(column.missing || 0), 0);
    const chips = [['文件', data.name], ['样本', data.rows], ['字段', data.columns.length], ['缺失单元格', missing], ['重复记录', data.duplicate_rows ?? 0]];
    $('dataset-summary').replaceChildren();
    chips.forEach(([label, value]) => { const chip = element('span', undefined, 'chip'); chip.append(document.createTextNode(`${label} `), element('strong', value)); $('dataset-summary').append(chip); });
    table($('preview-table'), data.preview || [], data.columns, 20);
    for (const id of ['target-select', 'split-column']) {
      $(id).replaceChildren(element('option', id === 'target-select' ? '请选择目标字段' : '请选择字段'));
      $(id).firstChild.value = '';
      data.columns.forEach((column) => { const option = element('option', `${column.name}（${kindLabel(column)}）`); option.value = column.name; $(id).append(option); });
    }
    const suggestedTarget = data.suggested_target || data.columns.find((column) => /^(label|target|y|标签|目标|类别)$/i.test(column.name))?.name;
    if (suggestedTarget) $('target-select').value = suggestedTarget;
    renderFeatures();
  }
  async function uploadDataset() {
    const file = $('dataset-file').files[0];
    if (!file) { notice('请先选择 CSV 或 Excel 文件。', 'error'); return; }
    if (!/\.(csv|xlsx)$/i.test(file.name)) { notice('请上传 .csv 或 .xlsx 文件。', 'error'); return; }
    const limit = state.catalog?.limits?.max_file_bytes || state.catalog?.limits?.max_bytes;
    if (limit && file.size > limit) { notice(`文件超过 ${Math.round(limit / 1024 / 1024)} MB 限制。`, 'error'); return; }
    state.uploading = true; $('upload-button').disabled = true; $('upload-button').textContent = '读取中…'; notice(''); updateTrainAvailability();
    try {
      const form = new FormData(); form.append('file', file);
      const data = await api('/datasets', { method: 'POST', body: form });
      invalidateRun(); renderDataset(data); notice(`已读取 ${data.rows} 条记录。请确认目标字段和输入字段。`, 'success');
    } catch (error) { notice(error.message, 'error'); }
    finally { state.uploading = false; $('upload-button').disabled = state.running; $('upload-button').textContent = '读取数据'; updateTrainAvailability(); }
  }
  function config() {
    const maxDepth = $('max-depth').value.trim();
    return {
      task: $('task-select').value, target: $('target-select').value, features: checkedFeatures(), algorithms: checkedAlgorithms(),
      split: $('split-select').value, split_column: $('split-select').value === 'random' ? null : $('split-column').value,
      test_size: Number($('test-size').value), seed: Number($('seed-input').value),
      params: { n_estimators: Number($('n-estimators').value), max_depth: Number(maxDepth), k: Number($('neighbors').value) },
      deduplicate: $('deduplicate').checked,
    };
  }
  async function train() {
    if (!state.dataset || state.running) return;
    const configuration = config();
    if (!configuration.target || !configuration.features.length || !configuration.algorithms.length) { notice('请先选择目标、输入字段和算法。', 'error'); return; }
    const limits = state.catalog?.limits || {};
    if (limits.max_features && configuration.features.length > limits.max_features) { notice(`最多选择 ${limits.max_features} 个输入字段。`, 'error'); return; }
    for (const id of ['seed-input', 'n-estimators', 'max-depth', 'neighbors']) {
      if (!$(id).checkValidity()) { $(id).reportValidity(); return; }
    }
    invalidateRun(); notice(''); state.jobRevision = state.revision; setRunning(true);
    $('job-panel').hidden = false; $('job-status').textContent = '正在创建训练任务'; $('job-message').textContent = ''; $('job-progress').value = 0; $('job-percent').textContent = '0%';
    try {
      const job = await api('/train', jsonOptions({ dataset_id: state.dataset.dataset_id, config: configuration }));
      state.jobId = job.job_id; storage('set', state.jobId); await pollJob();
    } catch (error) { setRunning(false); notice(error.message, 'error'); $('job-status').textContent = '任务未能启动'; $('job-message').textContent = error.message; }
  }
  function renderResults(models, failures = {}) {
    const target = $('results-table'); target.replaceChildren();
    if (models.length) {
      const node = element('table'); const thead = element('thead'); const head = element('tr');
      ['算法', '训练集指标', '测试集指标', '状态', '操作'].forEach((text) => head.append(element('th', text))); thead.append(head); node.append(thead);
      const tbody = element('tbody');
      models.forEach((model) => {
        const row = element('tr'); row.append(element('td', model.algorithm_label || model.algorithm || model.name));
        const trainCell = element('td'); trainCell.append(metricNodes(model.train_metrics)); row.append(trainCell);
        const testCell = element('td'); testCell.append(metricNodes(model.test_metrics)); row.append(testCell);
        const status = element('td'); status.append(element('span', '训练成功', 'badge')); row.append(status);
        const action = element('td'); const button = element('button', '选择并预测', 'small-button'); button.type = 'button';
        button.addEventListener('click', () => { $('model-select').value = modelId(model); selectModel(modelId(model)); $('predict-heading').scrollIntoView({ behavior: 'smooth', block: 'start' }); });
        action.append(button); row.append(action); tbody.append(row);
      }); node.append(tbody); target.append(node);
    }
    $('failure-list').replaceChildren();
    Object.entries(failures || {}).forEach(([algorithm, message]) => {
      const name = [...(state.catalog?.algorithms?.classification || []), ...(state.catalog?.algorithms?.regression || [])].find((item) => item.id === algorithm)?.label || algorithm;
      $('failure-list').append(element('div', `${name}：${typeof message === 'object' ? (message.message || JSON.stringify(message)) : message}`, 'failure'));
    });
    $('results-panel').hidden = !models.length && !Object.keys(failures || {}).length;
  }
  async function pollJob() {
    if (!state.jobId || state.polling) return;
    clearTimeout(state.pollTimer); state.polling = true;
    try {
      const job = await api(`/jobs/${encodeURIComponent(state.jobId)}`);
      const progress = Math.min(1, Math.max(0, Number(job.progress) || 0));
      $('job-panel').hidden = false; $('job-status').textContent = statusLabels[job.status] || job.status;
      $('job-progress').value = progress; $('job-percent').textContent = `${Math.round(progress * 100)}%`;
      $('job-message').textContent = job.message || job.error || '';
      if (state.jobRevision === state.revision) {
        state.currentModels = job.models || []; renderResults(state.currentModels, job.failures); updateModelOptions($('model-select').value);
      }
      if (terminal.has(job.status)) {
        setRunning(false); storage('set', null); state.jobId = null;
        await refreshModels(false);
        if (job.status === 'completed') {
          const models = job.models || [];
          notice(models.length ? `训练完成，${models.length} 个模型已保存。可以选择任意一个成功模型进行预测。` : '任务已结束，但没有成功模型。请查看失败原因。', models.length ? 'success' : 'error');
          if (state.jobRevision === state.revision && models.length && !$('model-select').value) { $('model-select').value = modelId(models[0]); await selectModel(modelId(models[0])); }
        } else notice(job.error || job.message || '训练没有完成，请查看任务提示后重试。', 'error');
      } else if (!document.hidden) state.pollTimer = setTimeout(pollJob, 1500);
    } catch (error) {
      if ([401, 403, 404].includes(error.status)) {
        setRunning(false); storage('set', null); state.jobId = null;
        $('job-status').textContent = '无法恢复该训练任务'; $('job-message').textContent = error.message;
        notice('该训练任务已不存在，或不属于当前浏览器会话。请重新上传数据并训练。', 'error');
        return;
      }
      $('job-message').textContent = `${error.message}；将在页面可见时重试。`;
      if (!document.hidden) state.pollTimer = setTimeout(pollJob, 4000);
    } finally { state.polling = false; }
  }
  function updateModelOptions(selected) {
    const select = $('model-select'); select.replaceChildren(); const empty = element('option', '请选择一个已训练模型'); empty.value = ''; select.append(empty);
    const currentIds = new Set(state.currentModels.map(modelId));
    const groups = [['本次训练 · 任意成功模型均可预测', state.currentModels], ['历史模型 · 按该模型的原输入规则预测', state.historyModels.filter((model) => !currentIds.has(modelId(model)))]];
    groups.forEach(([label, models]) => {
      if (!models.length) return;
      const group = element('optgroup'); group.label = label;
      models.forEach((model) => {
        const option = element('option', `${model.algorithm_label || model.algorithm || model.name} · ${model.dataset_name || model.name || ''} · ${model.task === 'regression' ? '回归' : '分类'}${model.created_at ? ` · ${formatDate(model.created_at)}` : ''}`);
        option.value = modelId(model); group.append(option);
      }); select.append(group);
    });
    select.value = selected || '';
  }
  async function refreshModels(showNotice = true) {
    $('refresh-models').disabled = true;
    try {
      const data = await api('/models'); state.historyModels = data.models || []; updateModelOptions($('model-select').value);
      if (showNotice) notice(`历史模型已刷新，共 ${state.historyModels.length} 个。`, 'success');
    } catch (error) { if (showNotice) notice(error.message, 'error'); }
    finally { $('refresh-models').disabled = false; }
  }
  function clearPrediction() { state.prediction = null; state.predictionCsv = null; $('prediction-results').hidden = true; }
  async function selectModel(id) {
    const request = ++state.modelRequest;
    const oldValues = {};
    $('single-inputs').querySelectorAll('input').forEach((input) => { oldValues[input.dataset.field] = input.value; });
    state.selectedModel = null; clearPrediction(); $('prediction-content').hidden = true; $('prediction-empty').hidden = false;
    if (!id) return;
    $('prediction-empty').textContent = '正在读取模型及输入规则…';
    try {
      const model = await api(`/models/${encodeURIComponent(id)}`);
      if (request !== state.modelRequest || $('model-select').value !== id) return;
      state.selectedModel = model; $('prediction-empty').hidden = true; $('prediction-content').hidden = false;
      const summary = $('model-summary'); summary.replaceChildren();
      summary.append(element('strong', `${model.algorithm_label || model.algorithm} · ${model.task === 'regression' ? '回归预测' : '分类预测'}`));
      summary.append(element('p', `预测目标：${model.target} ｜ 输入字段：${(model.features || []).join('、')}`));
      summary.append(element('p', `训练数据：${model.dataset_name || '—'}${model.created_at ? ` ｜ 保存时间：${formatDate(model.created_at)}` : ''}`));
      if (model.train_rows !== undefined) summary.append(element('p', `训练集 ${model.train_rows} 条 ｜ 测试集 ${model.test_rows} 条 ｜ 划分方式：${{ random: '随机划分', group: '按组划分', time: '按时间划分' }[model.config?.split] || '—'}`));
      const metricLine = element('p'); metricLine.append(document.createTextNode('留出测试集：'), metricNodes(model.test_metrics)); summary.append(metricLine);
      if (model.confusion_matrix && model.labels?.length) {
        const details = element('details', undefined, 'evaluation-details'); details.append(element('summary', '查看测试集混淆矩阵'));
        details.append(element('p', '行是真实类别，列是模型预测类别；对角线越多，判断正确的样本越多。'));
        const area = element('div', undefined, 'table-scroll');
        const rows = model.labels.map((label, rowIndex) => {
          const row = { '真实类别 / 预测类别': label }; model.labels.forEach((predicted, columnIndex) => { row[String(predicted)] = model.confusion_matrix[rowIndex][columnIndex]; }); return row;
        });
        table(area, rows, ['真实类别 / 预测类别', ...model.labels.map(String)], 20); details.append(area); summary.append(details);
      }
      if (model.warnings?.length) model.warnings.forEach((warning) => summary.append(element('p', `数据 / 训练提示：${warning}`)));
      const schema = model.feature_schema || (model.features || []).map((name) => ({ name, kind: 'numeric' }));
      $('single-inputs').replaceChildren();
      schema.forEach((feature, index) => {
        const label = element('label', undefined, 'field'); label.append(document.createTextNode(feature.name));
        const input = element('input'); input.dataset.field = feature.name; input.autocomplete = 'off';
        const numeric = isNumeric(feature);
        if (numeric) { input.type = 'number'; input.step = 'any'; } else {
          input.type = 'text'; const examples = feature.examples || []; if (examples.length) {
            const list = element('datalist'); list.id = `feature-values-${index}`; examples.forEach((value) => { const option = element('option'); option.value = String(value); list.append(option); }); input.setAttribute('list', list.id); label.append(list);
          }
        }
        if (Object.hasOwn(oldValues, feature.name)) input.value = oldValues[feature.name];
        else if (feature.default !== null && feature.default !== undefined) input.value = String(feature.default);
        input.placeholder = numeric ? '填写数值；留空按模型规则处理' : '填写类别；留空按模型规则处理';
        label.append(input, element('span', `${numeric ? '数值输入' : '类别输入'}${feature.examples?.length ? ` · 示例：${feature.examples.slice(0, 3).map(formatValue).join('、')}` : ''}`, 'hint'));
        $('single-inputs').append(label);
      });
    } catch (error) { if (request === state.modelRequest) { notice(error.message, 'error'); $('prediction-empty').textContent = '模型读取失败，请重新选择或刷新历史模型。'; } }
  }
  function renderPrediction(result, model) {
    state.prediction = result; state.predictionCsv = result.csv || null;
    const rows = result.rows || []; $('prediction-results').hidden = false;
    $('prediction-title').textContent = `${model.algorithm_label || model.algorithm} · 预测结果`;
    $('prediction-description').textContent = model.task === 'regression' ? `共预测 ${result.count ?? rows.length} 条记录；输出为目标“${model.target}”的预测数值。` : `共预测 ${result.count ?? rows.length} 条记录；输出为目标“${model.target}”的类别${result.probability_columns?.length ? '与类别概率' : ''}。`;
    $('prediction-summary').replaceChildren();
    if (rows.length === 1 && result.prediction_column) {
      const summary = element('div', undefined, 'single-result-card');
      summary.append(element('span', `预测 ${model.target}`, 'hint'), element('strong', formatValue(rows[0][result.prediction_column]), 'single-result-value'));
      for (const column of result.probability_columns || []) {
        summary.append(element('span', `${column.replace(/^wb_probability_/, '')}：${(Number(rows[0][column]) * 100).toFixed(1)}%`, 'hint'));
      }
      $('prediction-summary').append(summary);
    }
    table($('prediction-table'), rows, result.columns, 100);
    $('prediction-truncation').textContent = rows.length > 100 ? '页面仅展示前 100 条；下载文件包含完整返回结果。' : '';
    $('download-results').disabled = !rows.length && !result.csv;
  }
  async function predictSingle(event) {
    event.preventDefault(); const model = state.selectedModel; if (!model) return;
    const row = {};
    for (const input of $('single-inputs').querySelectorAll('input')) {
      const value = input.value.trim();
      if (!input.checkValidity()) { input.reportValidity(); return; }
      row[input.dataset.field] = value === '' ? null : input.type === 'number' ? Number(value) : value;
    }
    const id = modelId(model); $('predict-button').disabled = true; $('predict-button').textContent = '预测中…'; notice('');
    try { const result = await api(`/models/${encodeURIComponent(id)}/predict`, jsonOptions({ rows: [row] })); if (state.selectedModel && modelId(state.selectedModel) === id) renderPrediction(result, model); }
    catch (error) { notice(error.message, 'error'); }
    finally { $('predict-button').disabled = false; $('predict-button').textContent = '使用所选模型预测'; }
  }
  async function predictBatch() {
    const model = state.selectedModel; if (!model) return;
    const file = $('prediction-file').files[0]; if (!file) { notice('请先选择要预测的新数据文件。', 'error'); return; }
    if (!/\.(csv|xlsx)$/i.test(file.name)) { notice('请上传 .csv 或 .xlsx 文件。', 'error'); return; }
    const form = new FormData(); form.append('file', file); const id = modelId(model);
    $('batch-button').disabled = true; $('batch-button').textContent = '预测中…'; notice('');
    try { const result = await api(`/models/${encodeURIComponent(id)}/predict-file`, { method: 'POST', body: form }); if (state.selectedModel && modelId(state.selectedModel) === id) renderPrediction(result, model); }
    catch (error) { notice(error.message, 'error'); }
    finally { $('batch-button').disabled = false; $('batch-button').textContent = '批量预测'; }
  }
  function csv(rows, columns) {
    const names = columns?.length ? columns.map((column) => typeof column === 'string' ? column : column.name) : [...new Set(rows.flatMap((row) => Object.keys(row)))];
    const escape = (value) => {
      let text = value === null || value === undefined ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value);
      // Keep downloaded user text from being treated as spreadsheet formulas.
      if (typeof value === 'string' && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
      return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
    };
    return [names.map(escape).join(','), ...rows.map((row) => names.map((name) => escape(row[name])).join(','))].join('\r\n');
  }
  function download(text, name) {
    const blob = new Blob(['\uFEFF', text], { type: 'text/csv;charset=utf-8' }); const url = URL.createObjectURL(blob); const link = element('a'); link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function tab(single) {
    $('single-panel').hidden = !single; $('batch-panel').hidden = single;
    $('single-tab').classList.toggle('active', single); $('batch-tab').classList.toggle('active', !single);
    $('single-tab').setAttribute('aria-selected', String(single)); $('batch-tab').setAttribute('aria-selected', String(!single));
  }
  function wire() {
    $('theme-toggle').addEventListener('click', () => { const theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'; document.documentElement.dataset.theme = theme; try { localStorage.setItem('multimodel_ui_theme', theme); } catch (_) {} });
    $('upload-button').addEventListener('click', uploadDataset);
    $('task-select').addEventListener('change', () => { invalidateRun(); renderAlgorithms(); });
    $('target-select').addEventListener('change', () => { updateExcludedFeatures(); invalidateRun(); });
    $('split-select').addEventListener('change', () => {
      const mode = $('split-select').value; $('split-column-field').hidden = mode === 'random';
      $('split-help').textContent = mode === 'group' ? '同一个人 / 设备只会出现在训练或测试一侧，避免信息泄漏。' : mode === 'time' ? '较早的数据用于训练，较晚的数据用于测试。' : '适合相互独立的样本。';
      updateExcludedFeatures(); invalidateRun();
    });
    $('split-column').addEventListener('change', () => { updateExcludedFeatures(); invalidateRun(); });
    ['test-size', 'seed-input', 'deduplicate', 'n-estimators', 'max-depth', 'neighbors'].forEach((id) => $(id).addEventListener('change', invalidateRun));
    $('select-features').addEventListener('click', () => { $('feature-list').querySelectorAll('input:not(:disabled)').forEach((input) => { input.checked = true; }); invalidateRun(); });
    $('clear-features').addEventListener('click', () => { $('feature-list').querySelectorAll('input').forEach((input) => { input.checked = false; }); invalidateRun(); });
    $('train-button').addEventListener('click', train);
    $('refresh-models').addEventListener('click', () => refreshModels());
    $('model-select').addEventListener('change', () => selectModel($('model-select').value));
    $('single-tab').addEventListener('click', () => tab(true)); $('batch-tab').addEventListener('click', () => tab(false));
    $('single-form').addEventListener('submit', predictSingle); $('batch-button').addEventListener('click', predictBatch);
    $('download-results').addEventListener('click', () => { if (state.prediction) download(state.predictionCsv || csv(state.prediction.rows || [], state.prediction.columns), 'prediction_results.csv'); });
    $('download-input-template').addEventListener('click', () => {
      if (!state.selectedModel) return; const schema = state.selectedModel.feature_schema || (state.selectedModel.features || []).map((name) => ({ name }));
      const row = {}; schema.forEach((feature) => { row[feature.name] = feature.default ?? feature.examples?.[0] ?? ''; }); download(csv([row], state.selectedModel.features), 'prediction_input_template.csv');
    });
    $('download-example').addEventListener('click', (event) => {
      event.preventDefault(); const rows = [];
      for (let person = 1; person <= 8; person++) for (let sample = 0; sample < 20; sample++) { const engaged = sample % 2 === 0; rows.push({ subject_id: `person_${person}`, eeg_engagement_index: Number(((engaged ? 1.3 : .75) + (sample % 5) * .08 + person * .02).toFixed(2)), blink_freq: (engaged ? 11 : 19) + sample % 4, stability: Number(((engaged ? .83 : .52) - (sample % 3) * .025).toFixed(3)), hr_delta_baseline: (engaged ? 2 : 7) + sample % 3, label: engaged ? '投入' : '分散' }); }
      download(csv(rows), 'classroom_training_example.csv'); notice('示例是用于操作演示的人工数据，不代表真实设备效果。建议以 label 为目标，subject_id 为分组字段。');
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden) clearTimeout(state.pollTimer); else if (state.jobId) pollJob(); });
    window.addEventListener('pagehide', () => clearTimeout(state.pollTimer));
  }
  async function init() {
    wire();
    try {
      state.catalog = await api('/catalog'); renderAlgorithms();
      const limits = state.catalog.limits || {}; const parts = ['支持 .csv 与 .xlsx；每行一个样本，列中已有数值或类别特征'];
      const maxBytes = limits.max_file_bytes || limits.max_bytes;
      const size = limits.max_file_mb || (maxBytes ? Math.round(maxBytes / 1024 / 1024) : null);
      if (size) parts.push(`文件 ≤ ${size} MB`); if (limits.max_rows) parts.push(`≤ ${limits.max_rows.toLocaleString()} 行`); if (limits.max_columns) parts.push(`≤ ${limits.max_columns} 列`);
      $('upload-help').textContent = `${parts.join(' · ')}。`;
    } catch (error) { notice(error.message, 'error'); $('algorithm-list').replaceChildren(element('p', '无法加载算法，请检查后台后刷新页面。', 'hint')); }
    await refreshModels(false);
    const savedJob = storage('get');
    if (savedJob) { state.jobId = savedJob; state.jobRevision = state.revision; setRunning(true); $('job-panel').hidden = false; $('job-message').textContent = '正在恢复之前的训练任务…'; pollJob(); }
  }
  init();
})();
