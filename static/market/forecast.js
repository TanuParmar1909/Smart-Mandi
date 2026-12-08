function formatINR(value) {
    return "₹" + Number(value).toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

async function refreshMetadata(changedField) {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");
    const mandiEl = document.getElementById("mandi");

    const prevCrop = cropEl.value;
    const prevMandi = mandiEl.value;

    const params = new URLSearchParams();
    if (stateEl.value) params.set("state", stateEl.value);
    if (changedField !== "state" && cropEl.value) {
        params.set("commodity", cropEl.value);
    }

    const res = await fetch("/api/metadata/?" + params.toString());
    if (!res.ok) return;
    const meta = await res.json();

    if (changedField === "state") {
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
        // Fetch markets for newly selected state + crop
        const mParams = new URLSearchParams();
        if (stateEl.value) mParams.set("state", stateEl.value);
        if (cropEl.value) mParams.set("commodity", cropEl.value);
        const mRes = await fetch("/api/metadata/?" + mParams.toString());
        if (mRes.ok) {
            const mMeta = await mRes.json();
            populateMarkets(mMeta.market_details || mMeta.markets, prevMandi, Boolean(stateEl.value));
        }
        return;
    }

    populateMarkets(meta.market_details || meta.markets, prevMandi, Boolean(stateEl.value));
}

function populateMarkets(markets, prevMandi, hasStateFilter) {
    const mandiEl = document.getElementById("mandi");
    mandiEl.innerHTML = '<option value="">All Mandis (Median Across Selection)</option>';
    const seen = new Set();

    markets.forEach(function (item) {
        const marketName = typeof item === "string" ? item : item.market;
        const district = typeof item === "string" ? "" : item.district;
        const stateName = typeof item === "string" ? "" : item.state;
        const key = `${marketName}|${stateName}`;
        if (seen.has(key)) return;
        seen.add(key);

        const opt = document.createElement("option");
        opt.value = marketName;
        if (stateName) opt.dataset.state = stateName;
        if (typeof item === "string") {
            opt.textContent = marketName;
        } else {
            opt.textContent = hasStateFilter
                ? `${marketName} (${district})`
                : `${marketName} — ${district}, ${stateName}`;
        }
        mandiEl.appendChild(opt);
    });

    if (prevMandi && Array.from(mandiEl.options).some(o => o.value === prevMandi)) {
        mandiEl.value = prevMandi;
    }
}

async function predictPrice() {
    const crop = document.getElementById("crop").value;
    const stateEl = document.getElementById("state");
    const mandiEl = document.getElementById("mandi");
    const selectedOption = mandiEl.options[mandiEl.selectedIndex];
    const effectiveState = stateEl.value || (selectedOption && selectedOption.dataset.state) || "";
    const mandi = mandiEl.value;

    const params = new URLSearchParams({ commodity: crop, horizon: "15" });
    if (effectiveState) params.set("state", effectiveState);
    if (mandi) params.set("market", mandi);

    const res = await fetch("/api/forecast/?" + params.toString());
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById("current").textContent = formatINR(data.current_price) + " / qtl";
    document.getElementById("currentSub").textContent = data.anchor.is_real_anchor
        ? `AGMARKNET (${data.anchor.arrival_date}) • ${data.anchor.market}`
        : "DEMO fallback anchor";

    document.getElementById("day7").textContent = formatINR(data.day_7_price) + " / qtl";
    document.getElementById("day15").textContent = formatINR(data.day_15_price) + " / qtl";
    document.getElementById("riskCard").textContent = `${data.risk_level} (±${data.risk_spread_pct}%)`;

    const badge = document.getElementById("forecastBadge");
    badge.textContent = `${data.data_badge} • ML Model: ${data.ml_model_status}`;
    badge.className = "badge " + (data.is_demo_forecast ? "badge-demo" : "badge-real");

    const alertBox = document.getElementById("forecastModeAlert");
    if (alertBox) {
        if (data.is_demo_forecast) {
            alertBox.className = "demo-alert";
            alertBox.innerHTML =
                "<strong>DEMO FORECAST MODE:</strong> This commodity/selection is not backed by a validated LightGBM model " +
                "(either insufficient historical rows or did not beat the naive persistence baseline), so the 7-day and 15-day trajectory below " +
                "is clearly labelled <strong>DEMO DATA</strong> anchored to today's official AGMARKNET price. " +
                "(Validated LightGBM ML is active for <strong>Soyabean, Wheat, Cotton, Mustard, Maize</strong> across India.)";
        } else {
            alertBox.className = "ml-alert";
            const m = data.model_metrics || {};
            alertBox.innerHTML =
                `<strong>VALIDATED LIGHTGBM ML FORECAST (${data.commodity}):</strong> Trained across ` +
                `${m.states_count || 1} states &amp; ${m.markets_count || 1} mandis ` +
                `(Test ${m.test_period || "2025–2026"}: 1-day MAE ₹${m.one_step_mae}/qtl, MAPE ${m.one_step_mape_pct}%, ` +
                `R² ${m.one_step_r2}; 7-day MAE ₹${m.day7_mae}/qtl). Risk band uses P10/P90 quantile models.`;
        }
    }

    document.getElementById("analysis").textContent = data.disclaimer;

    renderPlotlyForecast(data);
}

function renderPlotlyForecast(data) {
    const chartEl = document.getElementById("plotlyChart");
    if (!chartEl || typeof Plotly === "undefined") return;

    const dates = data.series.map(p => p.date);
    const expected = data.series.map(p => p.expected);
    const upper = data.series.map(p => p.upper);
    const lower = data.series.map(p => p.lower);

    const modeLabel = data.is_demo_forecast ? "DEMO Expected Price" : "LightGBM Forecast";

    const traceBandUpper = {
        x: dates,
        y: upper,
        mode: "lines",
        line: { width: 0 },
        name: "Upper Risk Bound",
        hoverinfo: "skip",
        showlegend: false
    };

    const traceBandLower = {
        x: dates,
        y: lower,
        mode: "lines",
        line: { width: 0 },
        fill: "tonexty",
        fillcolor: "rgba(33, 140, 75, 0.16)",
        name: "Risk Uncertainty Band",
        hovertemplate: "Date: %{x}<br>Lower: ₹%{y:.2f}<extra></extra>"
    };

    const traceExpected = {
        x: dates,
        y: expected,
        mode: "lines+markers",
        line: { color: "#176b38", width: 3 },
        marker: { size: 6, color: "#218c4b" },
        name: modeLabel,
        hovertemplate: "Date: %{x}<br>Price: ₹%{y:.2f}/qtl<extra></extra>"
    };

    const layout = {
        title: `${data.commodity} (${data.market}, ${data.state}) — 15-Day Outlook [${data.is_demo_forecast ? "DEMO" : "ML"}]`,
        xaxis: { title: "Date" },
        yaxis: { title: "Wholesale Price (₹ / Quintal)" },
        margin: { t: 50, r: 25, l: 65, b: 50 },
        legend: { orientation: "h", y: -0.2 },
        paper_bgcolor: "white",
        plot_bgcolor: "#fafcfa"
    };

    Plotly.newPlot(chartEl, [traceBandUpper, traceBandLower, traceExpected], layout, { responsive: true });
}

document.addEventListener("DOMContentLoaded", async function () {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");

    if (cropEl.querySelector('option[value="Soyabean"]')) {
        cropEl.value = "Soyabean";
    }

    stateEl.addEventListener("change", async function () {
        await refreshMetadata("state");
        await predictPrice();
    });

    cropEl.addEventListener("change", async function () {
        await refreshMetadata("crop");
        await predictPrice();
    });

    document.getElementById("mandi").addEventListener("change", predictPrice);

    await refreshMetadata("crop");
    await predictPrice();
});
