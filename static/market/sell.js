function formatINR(value) {
    return "₹" + Number(value).toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

async function refreshCommoditiesForState() {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");
    const prevCrop = cropEl.value;

    const params = new URLSearchParams();
    if (stateEl.value) params.set("state", stateEl.value);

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

async function loadMarketBaseline() {
    const crop = document.getElementById("crop").value;
    const state = document.getElementById("state").value;

    const params = new URLSearchParams({ commodity: crop, horizon: "15" });
    if (state) params.set("state", state);

    const res = await fetch("/api/forecast/?" + params.toString());
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById("currentPrice").value = data.current_price;
    document.getElementById("expectedPrice").value = data.day_7_price;

    await optimizeSelling(true);
}

async function optimizeSelling(useForecastMeta = false) {
    const crop = document.getElementById("crop").value;
    const state = document.getElementById("state").value;
    const quantity = Number(document.getElementById("quantity").value);
    const currentPrice = Number(document.getElementById("currentPrice").value);
    const expectedPrice = Number(document.getElementById("expectedPrice").value);
    const storageCost = Number(document.getElementById("storageCost").value);
    const transportCost = Number(document.getElementById("transportCost").value);

    if (
        !Number.isFinite(quantity) ||
        !Number.isFinite(currentPrice) ||
        !Number.isFinite(expectedPrice) ||
        !Number.isFinite(storageCost) ||
        !Number.isFinite(transportCost) ||
        quantity <= 0 ||
        currentPrice < 0 ||
        expectedPrice < 0 ||
        storageCost < 0 ||
        transportCost < 0
    ) {
        alert("Please enter valid non-negative numbers (quantity > 0).");
        return;
    }

    const payload = {
        commodity: crop,
        state: state,
        quantity: quantity,
        current_price: useForecastMeta ? null : currentPrice,
        expected_price: useForecastMeta ? null : expectedPrice,
        storage_cost: storageCost,
        transport_cost: transportCost
    };

    const res = await fetch("/api/optimize-sell/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) {
        alert(data.error || "Optimization error.");
        return;
    }

    document.getElementById("sellNow").textContent = formatINR(data.sell_now_net);
    document.getElementById("waitSell").textContent = formatINR(data.wait_sell_net);
    document.getElementById("breakEven").textContent = formatINR(data.break_even_price) + " / qtl";
    document.getElementById("downsideNet").textContent = formatINR(data.downside_wait_net);

    document.getElementById("recommendation").innerHTML = `
        <strong>Decision: ${data.action}</strong> (Risk: ${data.risk_level})<br>
        ${data.summary}
    `;

    document.getElementById("optNote").textContent =
        `Data Mode: ${data.data_badge}. Downside net return reflects forecast uncertainty bounds; verify actual mandi rates and storage conditions before selling.`;
}

document.addEventListener("DOMContentLoaded", async function () {
    const cropEl = document.getElementById("crop");
    const stateEl = document.getElementById("state");

    if (cropEl.querySelector('option[value="Soyabean"]')) {
        cropEl.value = "Soyabean";
    }

    cropEl.addEventListener("change", loadMarketBaseline);
    stateEl.addEventListener("change", async function () {
        await refreshCommoditiesForState();
        await loadMarketBaseline();
    });

    await loadMarketBaseline();
});
