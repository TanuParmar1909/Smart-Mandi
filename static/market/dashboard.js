let latestDashboardData = null;

function formatINR(value) {
    return "₹" + Number(value).toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

async function refreshCommoditiesForState() {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");
    const prevCrop = cropEl.value;

    const params = new URLSearchParams();
    if (stateEl.value) {
        params.set("state", stateEl.value);
    }

    const res = await fetch("/api/metadata/?" + params.toString());
    if (!res.ok) return;
    const meta = await res.json();

    cropEl.innerHTML = "";
    meta.commodities.forEach(function (c) {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = c;
        cropEl.appendChild(opt);
    });

    if (meta.commodities.includes(prevCrop)) {
        cropEl.value = prevCrop;
    } else if (meta.commodities.includes("Soyabean")) {
        cropEl.value = "Soyabean";
    }
}

async function updateDashboard() {
    const crop = document.getElementById("crop").value;
    const state = document.getElementById("state").value;

    const params = new URLSearchParams({ commodity: crop });
    if (state) params.set("state", state);

    const res = await fetch("/api/dashboard/?" + params.toString());
    if (!res.ok) return;
    const data = await res.json();
    latestDashboardData = data;

    document.getElementById("currentPrice").textContent = formatINR(data.current_price);
    document.getElementById("currentSource").textContent = data.is_real_anchor
        ? `AGMARKNET (${data.anchor.arrival_date}) • ${data.anchor.market}`
        : "DEMO baseline price";

    document.getElementById("expectedPrice").textContent = formatINR(data.expected_price_7d);
    const expBadge = document.getElementById("expectedBadge");
    expBadge.textContent = data.is_demo_forecast ? "DEMO FORECAST (Next 7 Days)" : "LightGBM Forecast";
    expBadge.className = "badge " + (data.is_demo_forecast ? "badge-demo" : "badge-real");

    document.getElementById("bestMandi").textContent = data.best_mandi_name;
    document.getElementById("bestMandiPrice").textContent =
        formatINR(data.best_mandi_price) + " / quintal";

    document.getElementById("marketRisk").textContent = data.risk_level;
    document.getElementById("riskSpread").textContent =
        `Volatility spread: ±${data.risk_spread_pct}%`;

    const monthlySection = document.getElementById("monthlySection");
    const monthlyBody = document.getElementById("monthlyBody");
    if (data.monthly_summary && data.monthly_summary.length > 0) {
        monthlySection.style.display = "block";
        monthlyBody.innerHTML = "";
        data.monthly_summary.forEach(function (row) {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>${row.state}</td>
                <td>${row.price_nov_2026 !== null ? formatINR(row.price_nov_2026) : "-"}</td>
                <td>${row.price_oct_2026 !== null ? formatINR(row.price_oct_2026) : "-"}</td>
                <td>${row.price_nov_2025 !== null ? formatINR(row.price_nov_2025) : "-"}</td>
                <td>${row.mom_change_pct !== null ? row.mom_change_pct + "%" : "-"}</td>
                <td>${row.yoy_change_pct !== null ? row.yoy_change_pct + "%" : "-"}</td>
            `;
            monthlyBody.appendChild(tr);
        });
    } else {
        monthlySection.style.display = "none";
    }

    renderRecommendation();
}

function renderRecommendation() {
    const result = document.getElementById("result");
    if (!result || !latestDashboardData) return;

    const d = latestDashboardData;
    const badgeClass = d.is_demo_forecast ? "badge-demo" : "badge-real";
    result.innerHTML = `
        <span class="badge ${badgeClass}">${d.data_badge}</span>
        <h3>${d.commodity} — Recommended Action: ${d.recommendation_action}</h3>
        <p>${d.recommendation_summary}</p>
        <small>Note: Current price is grounded in SQLite AGMARKNET snapshot where available; multi-day future trajectory is clearly labelled DEMO DATA when historical series &lt; 30 days.</small>
    `;
}

document.addEventListener("DOMContentLoaded", async function () {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");

    if (cropEl.querySelector('option[value="Soyabean"]')) {
        cropEl.value = "Soyabean";
    }

    stateEl.addEventListener("change", async function () {
        await refreshCommoditiesForState();
        await updateDashboard();
    });

    cropEl.addEventListener("change", updateDashboard);

    await updateDashboard();
});
