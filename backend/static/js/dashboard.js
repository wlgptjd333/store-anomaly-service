/* 관리자 대시보드: Django 가 ORM 으로 집계해 json_script 로 넘긴 값으로 Chart.js 차트를 그린다.
 * (FastAPI 는 DB 를 모른다 — 집계는 Django 몫, analyses/dashboard.py)
 * 구성: Config · Data · View · Refresh · Entry
 */
(function () {
  "use strict";

  // ── Config ──
  const css = getComputedStyle(document.documentElement);
  const color = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
  const Config = {
    categoryColor: {                              // 분류 코드(actions.CATEGORY_KO 의 키) → 색. 이름은 서버가 보냄
      property_damage: color("--c-damage", "#b98000"), violence: color("--c-violence", "#c8371f"), loitering: color("--c-loiter", "#1a9a72"),
      theft_suspect: color("--c-theft", "#5a35a8"), emergency: color("--c-emergency", "#4c9be6"),
    },
    statusColor: { SUCCESS: "#3f8f5f", FAILURE: "#c2403a", STARTED: "#b8791a", PENDING: "#8a939a" },
    refreshSeconds: 30,
    refreshKey: "dashboard-auto-refresh",          // 보는 사람 브라우저에만 저장하는 편의 설정
  };

  // ── Data ──
  const Data = { chart: JSON.parse(document.getElementById("chart-data").textContent) };

  // ── View ──
  const draw = (id, config) => new Chart(document.getElementById(id), config);
  const countAxis = (extra = {}) => ({ beginAtZero: true, ticks: { precision: 0 }, ...extra });

  const View = {
    base() {
      Chart.defaults.color = color("--muted", "#555");
      Chart.defaults.borderColor = color("--line", "#ddd");
      Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
      Chart.defaults.font.size = 13;
      Chart.defaults.elements.bar.borderRadius = 0;
    },
    actionChart() {
      const rows = Data.chart.actions;
      const fill = rows.map((r) => Config.categoryColor[r.category]);
      draw("actionChart", {
        type: "bar",
        data: {
          labels: rows.map((r) => `${r.id} ${r.name_ko}`),
          datasets: [
            { label: "예측 건수", data: rows.map((r) => r.count - r.uncertain), backgroundColor: fill },
            { label: "그중 판단 불확실", data: rows.map((r) => r.uncertain), backgroundColor: fill.map((c) => c + "55") },
          ],
        },
        options: {
          indexAxis: "y", maintainAspectRatio: false,
          scales: { x: countAxis({ stacked: true }), y: { stacked: true } },
          plugins: {
            tooltip: { callbacks: { afterTitle: (items) => rows[items[0].dataIndex].category_ko } },
            legend: { display: false },            // 막대 색이 분류별이라 아래 HTML 범례로 대신
          },
          // 막대를 누르면 그 동작으로 예측된 작업 목록으로
          onClick: (_, els) => { if (els.length) View.goFilter({ action: rows[els[0].index].id }); },
        },
      });
      const legend = document.createElement("div");
      legend.className = "legend";
      legend.innerHTML = Object.entries(Data.chart.categories)
        .map(([code, name]) => `<span><i style="background:${Config.categoryColor[code]}"></i>${name}</span>`).join("")
        + '<span><i style="background:#9ca3af55"></i>옅은 색 = 판단 불확실</span><span>막대를 누르면 아래 목록이 그 동작으로 걸러집니다</span>';
      document.getElementById("actionChart").parentElement.after(legend);
    },
    rowBars(id, rows, label, fill, onPick) {        // 가로 막대 한 줄씩. 값은 이름 옆에 적어 축을 읽지 않아도 된다
      draw(id, {
        type: "bar",
        data: { labels: rows.map(label), datasets: [{ label: "작업 수", data: rows.map((r) => r.count), backgroundColor: fill, maxBarThickness: 18 }] },
        options: {
          indexAxis: "y", maintainAspectRatio: false, plugins: { legend: { display: false } },
          scales: { x: countAxis(), y: { grid: { display: false } } },
          onClick: (_, els) => { if (els.length) onPick(rows[els[0].index]); },
        },
      });
    },
    statusChart() {
      const rows = Data.chart.statuses;
      View.rowBars("statusChart", rows, (r) => `${r.label}  ${r.count}건`, rows.map((r) => Config.statusColor[r.status]),
        (r) => View.goFilter({ status: r.status }));
    },
    inputChart() {
      const rows = Data.chart.inputs;
      View.rowBars("inputChart", rows, (r) => [`${r.label}  ${r.count}건`, r.avg_seconds == null ? "처리 시간 없음" : `평균 처리 ${r.avg_seconds}초`],
        color("--field", "#8a939a"), () => {});
    },
    trendChart() {
      const rows = Data.chart.trend;
      const set = (label, key, c) => ({ label, data: rows.map((r) => r[key]), backgroundColor: c, stack: "jobs" });
      draw("trendChart", {
        type: "bar",
        data: {
          labels: rows.map((r) => r.day),
          datasets: [set("완료", "success", Config.statusColor.SUCCESS), set("실패", "failure", Config.statusColor.FAILURE),
                     set("대기·처리 중", "other", Config.statusColor.PENDING)],
        },
        options: { maintainAspectRatio: false, scales: { x: { stacked: true }, y: countAxis({ stacked: true }) },
                   plugins: { legend: { position: "bottom" } } },
      });
    },
    goFilter(extra) {                              // 기간은 그대로 두고 표 조건만 바꿔 이동
      const q = new URLSearchParams(location.search);
      ["page", "export"].forEach((k) => q.delete(k));
      Object.entries(extra).forEach(([k, v]) => q.set(k, v));
      location.href = `?${q}#jobs`;
    },
  };

  // ── Refresh: '30초마다 새로고침' (체크 상태는 이 브라우저에만 기억) ──
  const Refresh = {
    timer: null,
    get() { try { return localStorage.getItem(Config.refreshKey) === "1"; } catch (e) { return false; } },
    set(on) { try { localStorage.setItem(Config.refreshKey, on ? "1" : "0"); } catch (e) { /* 저장 못 해도 동작은 함 */ } },
    apply(on) {
      clearTimeout(Refresh.timer);
      if (on) Refresh.timer = setTimeout(() => location.reload(), Config.refreshSeconds * 1000);
    },
    init() {
      const box = document.getElementById("auto-refresh");
      if (!box) return;
      box.checked = Refresh.get();
      Refresh.apply(box.checked);
      box.addEventListener("change", () => { Refresh.set(box.checked); Refresh.apply(box.checked); });
    },
  };

  // ── Entry ──
  document.addEventListener("DOMContentLoaded", () => {
    View.base();
    View.actionChart();
    View.statusChart();
    View.inputChart();
    View.trendChart();
    Refresh.init();
    // 조건 고르면 바로 적용 (검색 칸은 Enter)
    document.querySelectorAll("#filter-form select, #filter-form input[type=checkbox]")
      .forEach((el) => el.addEventListener("change", () => el.form.requestSubmit()));
  });
})();
