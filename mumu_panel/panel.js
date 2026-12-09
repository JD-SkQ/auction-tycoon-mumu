const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN");
const time = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Singapore", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const dateTime = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Singapore", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const states = {
  running: ["运行中", "on"], stopped: ["已停止", "idle"],
  starting: ["启动中", "busy"], stopping: ["停止中", "busy"],
};
let snapshot = null;
let editing = false;
let pending = false;
let polling = false;
let revision = 0;
let deviceEditing = false;
let deviceBusy = false;
let diagnostics = "";

function checked(id, enabled) {
  $(id).setAttribute("aria-checked", String(enabled));
}

function show(message = "") {
  $("feedback").hidden = !message;
  $("feedback").textContent = message;
}

function showProfit(node, value) {
  node.textContent = value == null ? "—" : `${value > 0 ? "+" : ""}${number.format(value)}`;
  node.dataset.profit = value > 0 ? "up" : value < 0 ? "down" : "";
}

function render(data) {
  snapshot = data;
  const [label, tone] = states[data.state] || states.stopped;
  $("connection").textContent = label;
  $("connection").dataset.tone = tone;
  $("start-run").disabled = pending || data.state !== "stopped";
  $("stop-run").disabled = pending || !["starting", "running"].includes(data.state);
  const match = data.match;
  $("live-phase").textContent = match?.room || (match ? "恢复当前对局" : data.waiting || label);
  const phase = match?.phase === "拍卖大亨大厅" ? "匹配中" : match?.phase;
  const details = match ? [phase || "进入对局中", match.round ? `第 ${match.round} 回合` : "",
    Number.isInteger(match.timer) ? `${match.timer} 秒` : ""] : [];
  $("live-detail").textContent = details.filter(Boolean).join(" · ") || (data.state === "running" ? "等待匹配" : "当前没有自动对局");
  $("wallet").textContent = data.wallet == null ? "—" : number.format(data.wallet);
  showProfit($("profit"), data.profit);
  $("last-room").textContent = data.last_room || "已核实结算";
  if (!editing) {
    checked("schedule", data.settings.schedule.enabled);
    $("start-time").value = data.settings.schedule.start;
    $("stop-time").value = data.settings.schedule.stop;
  }
  $("schedule").disabled = pending;
  $("start-time").disabled = pending;
  $("stop-time").disabled = pending;
  $("save").disabled = pending || !editing;
  renderDevice(data);
  renderObservedModel(data.observed_model);
  $("schedule-detail").textContent = editing ? "定时尚未保存" : data.next
    ? `下次${data.next.running ? "开始" : "停止"} ${dateTime.format(new Date(data.next.at))}` : "定时未启用";
  const list = $("history");
  list.replaceChildren();
  for (const row of data.recent) {
    const line = document.createElement("li");
    const what = document.createElement("span");
    what.textContent = row.room && ["开始一局", "完成一局"].includes(row.event) ? `${row.room} · ${row.event}` : row.event;
    const profit = document.createElement("small");
    if (row.delta != null) showProfit(profit, row.delta);
    const stamp = document.createElement("time");
    if (row.at) {
      stamp.dateTime = row.at;
      stamp.textContent = time.format(new Date(row.at));
    }
    line.append(what, profit, stamp);
    list.append(line);
  }
  if (!list.children.length) {
    const empty = document.createElement("li");
    empty.textContent = "还没有对局记录";
    list.append(empty);
  }
}

function renderDevice(data = snapshot) {
  const blocked = !data || data.state !== "stopped" || pending || deviceBusy;
  if (data && !deviceEditing) {
    $("device-root").value = data.settings.mumu.root;
    $("device-index").value = data.settings.mumu.instance;
    $("device-adb").value = data.settings.mumu.adb;
  }
  for (const id of ["device-root", "device-index", "device-adb", "device-find", "device-check"]) {
    $(id).disabled = blocked;
  }
  $("device-save").disabled = blocked || !deviceEditing;
}

function modelLine(parent, title, detail) {
  const headline = document.createElement("strong");
  headline.textContent = title;
  const text = document.createElement("p");
  text.className = "muted";
  text.textContent = detail;
  parent.append(headline, text);
}

function renderObservedModel(model) {
  const card = $("model-observed");
  card.replaceChildren();
  if (!model) {
    modelLine(card, "尚无实盘模型记录", "自动对局开始后会显示本局实际使用的模型。");
    return;
  }
  const title = [model.current ? "本局实盘" : "最近实盘", model.room, model.character].filter(Boolean).join(" · ");
  const digest = model.digest ? `基础权重 ${model.digest.slice(0, 12)}` : "未记录模型权重";
  const ranker = model.ranker ? `选卡 ${model.ranker}` : "";
  modelLine(card, title, [digest, ranker].filter(Boolean).join(" · "));
  card.title = [model.folder, model.digest, model.ranker_digest].filter(Boolean).join("\n");
}

async function post(route, body) {
  const response = await fetch(route, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function refreshModels() {
  const list = $("models");
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error();
    const {models} = await response.json();
    list.replaceChildren();
    for (const model of models) {
      const item = document.createElement("li");
      const weight = model.available ? model.name : model.error || "权重文件缺失或尚未配置";
      const ranker = model.ranker ? (model.ranker_available ? `选卡 ${model.ranker}` : "选卡文件缺失") : "";
      modelLine(item, `${model.room} · 发布配置`, [weight, ranker].filter(Boolean).join(" · "));
      if (model.digest) item.title = model.digest;
      list.append(item);
    }
  } catch {
    const item = document.createElement("li");
    item.className = "muted";
    item.textContent = "暂时无法读取发布配置";
    list.replaceChildren(item);
  }
}

async function refresh() {
  if (pending || polling) return;
  polling = true;
  const version = revision;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (version !== revision) return;
    render(data);
    if (data.error) show(data.error);
    else if ($("feedback").dataset.offline === "true") show();
    $("feedback").dataset.offline = "false";
  } catch {
    if (version !== revision) return;
    $("connection").textContent = "连接中断";
    $("connection").dataset.tone = "idle";
    for (const id of ["start-run", "stop-run", "schedule", "start-time", "stop-time", "save"]) $(id).disabled = true;
    renderDevice(null);
    $("feedback").dataset.offline = "true";
    show("本机面板暂时未响应，正在重连。");
  } finally {
    polling = false;
  }
}

async function update(route, body, savedMessage, savedSchedule = false) {
  if (!snapshot || pending) return;
  ++revision;
  pending = true;
  render(snapshot);
  try {
    const data = await post(route, body);
    if (savedSchedule) editing = false;
    if (route === "/api/mumu/settings") deviceEditing = false;
    snapshot = data;
    show(data.error || savedMessage);
  } catch (error) {
    show(error.message || "本机面板未响应。");
  } finally {
    pending = false;
    render(snapshot);
  }
}

function deviceValues() {
  return {root: $("device-root").value.trim(), instance: $("device-index").valueAsNumber, adb: $("device-adb").value.trim()};
}

function deviceMessage(label, tone, detail = "") {
  $("device-status").textContent = label;
  $("device-status").dataset.tone = tone;
  $("device-detail").textContent = detail;
}

function paintFrame(data) {
  const details = `实例 ${data.instance} · Android ${data.version} · ${data.width} × ${data.height} · 截图 ${data.capture_ms} ms`;
  const resolution = data.compatible ? "" : " · 自动对局使用 1280 × 720";
  deviceMessage(data.compatible ? "已连接" : "需调整分辨率", data.compatible ? "on" : "error", `${data.adb} · ${details}${resolution}`);
  $("device-frame").src = `data:image/jpeg;base64,${data.image}`;
  $("device-frame").hidden = false;
}

async function checkDevice(discover) {
  if (!$("device-form").reportValidity()) return;
  const values = deviceValues();
  $("device-frame").hidden = true;
  deviceBusy = true;
  renderDevice();
  deviceMessage(discover ? "查找中" : "检测中", "busy");
  try {
    const data = await post(discover ? "/api/mumu/discover" : "/api/mumu/check", values);
    if (discover) {
      deviceEditing = true;
      $("device-root").value = data.root;
      const list = $("device-list");
      list.replaceChildren();
      for (const device of data.instances) {
        const option = document.createElement("option");
        option.value = device.index;
        option.label = device.name || `实例 ${device.index}`;
        list.append(option);
      }
      const detail = data.instances.map(device => `${device.index} ${device.name || "MuMu"}${device.running ? "（运行中）" : ""}`).join(" · ");
      $("device-instances").textContent = detail;
      $("device-instances").hidden = !detail;
      deviceMessage("已找到 MuMu", "idle", detail ? "选择实例，再检测连接。" : "目前没有发现实例，请先在 MuMu 创建实例。");
    } else {
      paintFrame(data);
    }
  } catch (error) {
    deviceMessage("连接未通过", "error", error.message || "请检查 MuMu 设置。");
  } finally {
    deviceBusy = false;
    renderDevice();
  }
}

async function readLogs() {
  try {
    const response = await fetch("/api/logs");
    if (!response.ok) throw new Error();
    const logs = await response.json();
    $("logs-path").textContent = logs.directory;
    const events = logs.events.map(row => [row.time, row.event, row.folder, row.message || row.reason].filter(Boolean).join("  ")).join("\n");
    const startup = logs.startup.trim();
    const content = [events, startup ? `启动日志\n${startup}` : ""].filter(Boolean).join("\n\n") || "还没有日志。";
    $("logs-content").textContent = content;
    diagnostics = [$("device-detail").textContent, $("model-observed").textContent, content].join("\n");
    $("logs-copy").disabled = false;
  } catch {
    $("logs-content").textContent = "暂时无法读取日志。";
    $("logs-copy").disabled = true;
  }
}

$("start-run").addEventListener("click", () => update("/api/run", { running: true }, ""));
$("stop-run").addEventListener("click", () => update("/api/run", { running: false }, ""));
$("schedule").addEventListener("click", () => {
  editing = true;
  checked("schedule", $("schedule").getAttribute("aria-checked") !== "true");
  render(snapshot);
});
$("schedule-form").addEventListener("input", () => { editing = true; render(snapshot); });
$("schedule-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const enabled = $("schedule").getAttribute("aria-checked") === "true";
  update("/api/schedule", { enabled, start: $("start-time").value, stop: $("stop-time").value }, "定时已保存。", true);
});
$("device-form").addEventListener("input", () => {
  deviceEditing = true;
  $("device-frame").hidden = true;
  deviceMessage("未检测", "idle", "设置已修改，检测通过后可保存。");
  renderDevice();
});
$("device-form").addEventListener("submit", (event) => {
  event.preventDefault();
  update("/api/mumu/settings", deviceValues(), "MuMu 设置已保存。");
});
$("device-find").addEventListener("click", () => checkDevice(true));
$("device-check").addEventListener("click", () => checkDevice(false));
$("logs").addEventListener("toggle", () => { if ($("logs").open) readLogs(); });
$("logs-refresh").addEventListener("click", readLogs);
$("logs-folder").addEventListener("click", () => update("/api/log-folder", {}, "已打开日志目录。"));
$("logs-copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(diagnostics);
    show("诊断信息已复制。");
  } catch {
    show("无法访问剪贴板，可手动复制日志文本。");
  }
});
refresh();
refreshModels();
setInterval(refresh, 3000);
setInterval(refreshModels, 15000);
