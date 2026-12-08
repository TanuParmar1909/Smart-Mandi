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

async function compareMandis() {
    const crop = document.getElementById("crop").value;
    const state = document.getElementById("state").value;
    const quantity = Number(document.getElementById("quantity").value);
    const transportRateEl = document.getElementById("transportRate");
    const transportRate = transportRateEl ? Number(transportRateEl.value) : 0.65;

    const table = document.getElementById("mandiTable");
    const bestMandi = document.getElementById("bestMandi");
    const bestDetails = document.getElementById("bestDetails");
    const badgeEl = document.getElementById("comparisonBadge");

    if (!quantity || quantity <= 0 || !Number.isFinite(transportRate) || transportRate < 0) {
        alert("Please enter a valid quantity (> 0) and transport rate (>= 0).");
        return;
    }

    const params = new URLSearchParams({
        commodity: crop,
        quantity: String(quantity),
        transport_rate: String(transportRate)
    });
    if (state) params.set("state", state);

    const res = await fetch("/api/compare-mandis/?" + params.toString());
    const data = await res.json();
    if (!res.ok) {
        alert(data.error || "Unable to compare mandis.");
        return;
    }

    if (badgeEl) {
        badgeEl.textContent = data.data_badge;
    }

    table.innerHTML = "";
    data.mandis.forEach(function (mandi, idx) {
        const row = document.createElement("tr");
        const statusClass = mandi.status === "High Price Spread" ? "status-pill status-warn" : "status-pill";
        row.innerHTML = `
            <td class="${idx === 0 ? "best" : ""}">${mandi.market}<br><small>${mandi.district}, ${mandi.state}</small></td>
            <td>${formatINR(mandi.modal_price)}<br><small>Min ${formatINR(mandi.min_price)} / Max ${formatINR(mandi.max_price)} • ${mandi.grade} (${mandi.variety})</small></td>
            <td>~${mandi.distance_km} km <small>(Demo)</small></td>
            <td>${formatINR(mandi.transport_cost)} <small>(Demo)</small></td>
            <td class="${idx === 0 ? "best" : ""}">${formatINR(mandi.net_return)}</td>
            <td><span class="${statusClass}">${mandi.status}</span></td>
        `;
        table.appendChild(row);
    });

    const best = data.best_mandi;
    bestMandi.textContent = `${best.market} (${best.state})`;
    bestDetails.textContent =
        `Estimated net return: ${formatINR(best.net_return)} for ${quantity} quintals of ${crop} ` +
        `(Modal price: ${formatINR(best.modal_price)}/qtl, Est. demo transport: ${formatINR(best.transport_cost)}).`;
}

document.addEventListener("DOMContentLoaded", async function () {
    const stateEl = document.getElementById("state");
    const cropEl = document.getElementById("crop");

    if (cropEl.querySelector('option[value="Soyabean"]')) {
        cropEl.value = "Soyabean";
    }

    stateEl.addEventListener("change", async function () {
        await refreshCommoditiesForState();
        await compareMandis();
    });

    cropEl.addEventListener("change", compareMandis);

    await compareMandis();
});
