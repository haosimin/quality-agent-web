function $(id) {
  return document.getElementById(id);
}

let currentMode = "single";
let lastBatchRunId = "";
let lastBatchTop = [];

function formatNum(n) {
  if (n === null || n === undefined) return "-";
  const x = Number(n);
  if (Number.isNaN(x)) return "-";
  if (Math.abs(x) >= 1000) return x.toFixed(0);
  if (Math.abs(x) >= 10) return x.toFixed(2);
  return x.toFixed(4);
}

function setLog(text) {
  const box = $("logBox");
  if (!box) return;
  box.textContent = text;
}

function setHidden(step, hidden) {
  const el = $("step-" + step);
  if (!el) return;
  if (hidden) el.classList.add("isHidden");
  else el.classList.remove("isHidden");
}

function setActiveStep(step) {
  document.querySelectorAll(".stepBtn").forEach((b) => {
    const s = b.dataset.step;
    if (s === step) b.classList.add("stepBtn--active");
    else b.classList.remove("stepBtn--active");
  });

  setHidden("identify", step !== "identify");
  setHidden("attribute", step !== "attribute");
  setHidden("repair", step !== "repair");
  setHidden("evaluate", step !== "evaluate");
}

function mapTypeLabel(k) {
  const n = Number(k);
  if (n === 1) return "尖峰";
  if (n === 2) return "漂移";
  if (n === 3) return "缺失";
  if (n === 4) return "时间异常(示意)";
  return String(k);
}

function mapLayerLabel(k) {
  const n = Number(k);
  if (n === 0) return "传感器层";
  if (n === 1) return "网络层";
  if (n === 2) return "存储层";
  return String(k);
}

function prettyCountObj(obj, mapper) {
  if (!obj || typeof obj !== "object") return "{}";
  const entries = Object.entries(obj).sort((a, b) => Number(a[0]) - Number(b[0]));
  if (!entries.length) return "未检测到异常点（当前样本可能整体正常）";
  const out = {};
  entries.forEach(([k, v]) => {
    out[mapper(k)] = v;
  });
  return JSON.stringify(out, null, 2);
}

function prettyLocationPoints(summary) {
  const rows = summary.location_points_preview || [];
  if (!rows.length) {
    return "未检测到可定位异常点（当前样本可能整体正常）";
  }
  const total = Number(summary.location_points_total || rows.length);
  const obj = summary.location_object || "-";
  const head = `定位对象: ${obj}\n定位点总数: ${total}\n`;
  const body = rows
    .slice(0, 12)
    .map((r, i) => {
      return `${i + 1}. 时间=${r["定位时间"]} | 归因点=${r["归因点"]} | 空间=${r["定位空间"]} | 对象=${r["定位对象"]}`;
    })
    .join("\n");
  return `${head}\n${body}`;
}

function openTopModal() {
  $("topModal").classList.remove("isHidden");
}

function closeTopModal() {
  $("topModal").classList.add("isHidden");
}

async function showTopSampleDetail(idx) {
  const row = lastBatchTop[idx];
  if (!row || !lastBatchRunId) return;
  const sub = row.run_subdir;
  $("topModalTitle").textContent = `#${idx + 1} ${row.file_name}（异常点 ${row.num_anomaly_points}）`;
  $("topModalDlDetail").href = `/runs/${lastBatchRunId}/${sub}/repair_detail.csv`;
  $("topModalDlSummary").href = `/runs/${lastBatchRunId}/${sub}/summary.json`;
  $("topModalDlLocate").href = `/runs/${lastBatchRunId}/${sub}/anomaly_points.csv`;
  $("topModalLocate").textContent = "定位明细加载中…";
  $("topModalImg").removeAttribute("src");
  openTopModal();
  try {
    const r = await fetch(`/runs/${lastBatchRunId}/${sub}/summary.json?ts=${Date.now()}`);
    const s = await r.json();
    $("topModalLocate").textContent = prettyLocationPoints(s || {});
    const modalPlot =
      (s && s.plot_data_url) ||
      `/runs/${lastBatchRunId}/${sub}/before_after.png?ts=${Date.now()}`;
    $("topModalImg").src = modalPlot;
  } catch (e) {
    $("topModalLocate").textContent = "定位明细加载失败，请直接下载 anomaly_points.csv 查看。";
    $("topModalImg").src = `/runs/${lastBatchRunId}/${sub}/before_after.png?ts=${Date.now()}`;
  }
}

function setBatchImage(imgId, hintId, src) {
  const img = $(imgId);
  const hint = $(hintId);
  if (!img || !hint) return;
  hint.classList.add("isHidden");
  img.onerror = () => {
    hint.classList.remove("isHidden");
  };
  img.onload = () => {
    hint.classList.add("isHidden");
  };
  img.src = src;
}

async function runAgent() {
  if (currentMode === "batch") {
    await runBatch();
    return;
  }
  await runSingle();
}

async function runSingle() {
  const fileInput = $("fileInput");
  if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
    setLog("请先选择一个文件（.xlsx/.xls/.csv）。");
    return;
  }

  const file = fileInput.files[0];
  setLog("上传中…请稍等（单文件运行中）");
  $("btnRun").disabled = true;

  try {
    const fd = new FormData();
    fd.append("file", file, file.name);
    const res = await fetch("/run", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      const msg = data && data.error ? data.error : "运行失败";
      throw new Error(msg);
    }

    const summary = data.summary || {};
    const runId = data.run_id;
    $("outAnom").textContent = String(summary.num_anomaly_points ?? "-");
    $("outDev").textContent = `${formatNum(summary.dev_before)} → ${formatNum(summary.dev_after)}`;
    $("outZ").textContent = `${formatNum(summary.anom_z_before)} → ${formatNum(summary.anom_z_after)}`;
    $("outBase").textContent = formatNum(summary.baseline_median);
    $("outType").textContent = prettyCountObj(summary.anomaly_type_counts, mapTypeLabel);
    $("outLayer").textContent = prettyCountObj(summary.anomaly_layer_counts, mapLayerLabel);
    $("outLocate").textContent = prettyLocationPoints(summary);
    // 优先用接口内联图（云上避免二次 GET /runs/... 失败导致破图）
    const plotSrc =
      data.plot_data_url ||
      `/runs/${runId}/before_after.png?ts=${Date.now()}`;
    $("outPlot").src = plotSrc;
    $("dlDetail").href = `/runs/${runId}/repair_detail.csv`;
    $("dlSummary").href = `/runs/${runId}/summary.json`;
    $("dlLocate").href = `/runs/${runId}/anomaly_points.csv`;
    setLog(
      "单文件运行完成。\n\n" +
        `run_id: ${runId}\n` +
        `样本: ${summary.sample || file.name}\n` +
        `异常点数: ${summary.num_anomaly_points}\n` +
        `Dev: ${summary.dev_before} → ${summary.dev_after}\n` +
        `AnomZ: ${summary.anom_z_before} → ${summary.anom_z_after}`
    );
    setActiveStep("evaluate");
  } catch (e) {
    setLog("运行失败：\n" + String(e));
  } finally {
    $("btnRun").disabled = false;
  }
}

async function runBatch() {
  const batchInput = $("batchFileInput");
  const maxFiles = Number($("batchMaxFiles").value || "0");
  if (!batchInput || !batchInput.files || batchInput.files.length === 0) {
    setLog("请先选择批处理文件（可多选 .xlsx/.xls/.csv，或上传 .zip）。");
    return;
  }
  setLog("批处理启动中…（可能耗时较长，请耐心等待）");
  $("batchProgress").value = 0;
  $("batchProgressText").textContent = "任务启动中…";
  $("btnRun").disabled = true;
  try {
    const fd = new FormData();
    fd.append("max_files", String(maxFiles));
    Array.from(batchInput.files).forEach((f) => {
      fd.append("files", f, f.webkitRelativePath || f.name);
    });
    const resStart = await fetch("/run_batch_async_upload", {
      method: "POST",
      body: fd,
    });
    const startData = await resStart.json();
    if (!resStart.ok) {
      const msg = startData && startData.error ? startData.error : "批处理启动失败";
      throw new Error(msg);
    }

    const jobId = startData.job_id;
    let done = false;
    let data = null;
    while (!done) {
      await new Promise((r) => setTimeout(r, 1200));
      const jr = await fetch(`/job/${jobId}`);
      const jd = await jr.json();
      if (!jr.ok) {
        throw new Error(jd.error || "任务状态查询失败");
      }
      const total = Number(jd.total || 0);
      const processed = Number(jd.processed || 0);
      const pct = total > 0 ? Math.min(100, Math.round((processed / total) * 100)) : 0;
      $("batchProgress").value = pct;
      $("batchProgressText").textContent = `${processed}/${total} (${pct}%) ${jd.message || ""}`;
      if (jd.logs_tail && jd.logs_tail.length) {
        setLog("批处理运行中…\n" + jd.logs_tail.join("\n"));
      }

      if (jd.status === "done") {
        data = jd.result;
        done = true;
      } else if (jd.status === "error") {
        throw new Error(jd.error || "批处理失败");
      }
    }

    if (!data || !data.aggregate) {
      throw new Error("批处理结果为空或缺少 aggregate");
    }
    if (!data.artifacts) {
      throw new Error("批处理结果缺少 artifacts");
    }
    const runId = data.run_id;
    lastBatchRunId = runId;
    const ag = data.aggregate || {};
    $("bTotal").textContent = String(ag.total_files ?? "-");
    $("bSuccFail").textContent = `${ag.success_files ?? "-"} / ${ag.failed_files ?? "-"}`;
    $("bDev").textContent = `${formatNum(ag.mean_dev_before)} → ${formatNum(ag.mean_dev_after)}`;
    $("bZ").textContent = `${formatNum(ag.mean_anom_z_before)} → ${formatNum(ag.mean_anom_z_after)}`;
    setBatchImage("bImgDev", "bImgDevHint", `/runs/${runId}/batch_effect_dev_before_after.png?ts=${Date.now()}`);
    setBatchImage("bImgAnom", "bImgAnomHint", `/runs/${runId}/batch_anomaly_points_bar.png?ts=${Date.now()}`);

    const top = data.top10 || [];
    lastBatchTop = top;
    const topBox = $("bTopList");
    if (topBox) {
      if (!top.length) {
        topBox.textContent = "暂无成功样本可展示";
      } else {
        topBox.innerHTML = top
          .map(
            (r, i) => `
            <div class="topItemLite topItemLite--click" data-top-idx="${i}">
              <div>#${i + 1} ${r.file_name}</div>
              <div>异常点: ${r.num_anomaly_points}</div>
            </div>`
          )
          .join("");
      }
    }
    $("bErrList").textContent = JSON.stringify(data.errors_preview || [], null, 2);
    $("bDlSummaryJson").href = `/runs/${runId}/batch_summary.json`;
    $("bDlSummaryCsv").href = `/runs/${runId}/batch_summary_table.csv`;
    $("bDlReportMd").href = `/runs/${runId}/项目自动报告_完整.md`;
    $("bDlMethodMd").href = `/runs/${runId}/方法公式依据_自动生成.md`;

    $("batchProgress").value = 100;
    $("batchProgressText").textContent = "批处理完成";

    setLog(
      "批处理完成。\n\n" +
        `run_id: ${runId}\n` +
        `目录: ${data.root}\n` +
        `总文件: ${ag.total_files}, 成功: ${ag.success_files}, 失败: ${ag.failed_files}\n` +
        `平均 Dev: ${ag.mean_dev_before} → ${ag.mean_dev_after}\n` +
        `平均 AnomZ: ${ag.mean_anom_z_before} → ${ag.mean_anom_z_after}`
    );
    setActiveStep("evaluate");
  } catch (e) {
    setLog("批处理失败：\n" + String(e));
  } finally {
    $("btnRun").disabled = false;
  }
}

function setMode(mode) {
  currentMode = mode;
  const isBatch = mode === "batch";
  $("modeSingle").classList.toggle("segBtn--active", !isBatch);
  $("modeBatch").classList.toggle("segBtn--active", isBatch);
  $("batchControls").classList.toggle("isHidden", !isBatch);
  $("fileInput").disabled = isBatch;
  $("batchFileInput").disabled = !isBatch;
}

function init() {
  setActiveStep("identify");

  document.querySelectorAll(".stepBtn").forEach((b) => {
    b.addEventListener("click", () => {
      setActiveStep(b.dataset.step);
    });
  });

  $("btnRun").addEventListener("click", runAgent);
  $("modeSingle").addEventListener("click", () => setMode("single"));
  $("modeBatch").addEventListener("click", () => setMode("batch"));
  $("topModalClose").addEventListener("click", closeTopModal);
  $("topModalMask").addEventListener("click", closeTopModal);
  $("bTopList").addEventListener("click", (e) => {
    const el = e.target.closest("[data-top-idx]");
    if (!el) return;
    const idx = Number(el.getAttribute("data-top-idx"));
    if (Number.isNaN(idx)) return;
    showTopSampleDetail(idx);
  });
  setMode("single");

  setLog("等待你的输入…\n1) 选择文件\n2) 点击运行系统");
}

document.addEventListener("DOMContentLoaded", init);

