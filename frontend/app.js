/**
 * House Price Predictor — Frontend Application
 * Handles form interaction, API calls, Chart.js visualizations,
 * and animated UI updates.
 */

const API_BASE = window.location.origin;

// ═══ Initialisation ════════════════════════════════════════════════════════════

document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initStarRating();
    initForm();
    loadModelInfo();
    loadModelComparison();
    loadFeatureImportance();
});

// ═══ Tab Navigation ════════════════════════════════════════════════════════════

function initTabs() {
    const buttons = document.querySelectorAll(".tab-btn");
    buttons.forEach(btn => {
        btn.addEventListener("click", () => {
            const target = btn.dataset.tab;

            // Toggle active button
            buttons.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");

            // Toggle active panel
            document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
            document.getElementById(`tab-${target}`).classList.add("active");
        });
    });
}

// ═══ Star Rating ═══════════════════════════════════════════════════════════════

function initStarRating() {
    const stars = document.querySelectorAll(".star");
    const hidden = document.getElementById("overall_qual");
    const label = document.getElementById("qualLabel");

    const labels = {
        1: "Very Poor", 2: "Poor", 3: "Fair", 4: "Below Average",
        5: "Average", 6: "Above Average", 7: "Good", 8: "Very Good",
        9: "Excellent", 10: "Very Excellent",
    };

    stars.forEach(star => {
        star.addEventListener("click", () => {
            const val = parseInt(star.dataset.value);
            hidden.value = val;
            stars.forEach(s => {
                s.classList.toggle("active", parseInt(s.dataset.value) <= val);
            });
            label.textContent = `${val} / 10 — ${labels[val]}`;
        });

        star.addEventListener("mouseenter", () => {
            const val = parseInt(star.dataset.value);
            stars.forEach(s => {
                const v = parseInt(s.dataset.value);
                s.style.color = v <= val ? "#f59e0b" : "";
            });
        });

        star.addEventListener("mouseleave", () => {
            const current = parseInt(hidden.value);
            stars.forEach(s => {
                s.style.color = "";
            });
        });
    });
}

// ═══ Form Handling ═════════════════════════════════════════════════════════════

function initForm() {
    const form = document.getElementById("houseForm");
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        await makePrediction();
    });

    form.addEventListener("reset", () => {
        // Delay to let the reset take effect
        setTimeout(() => {
            document.getElementById("resultsSection").style.display = "none";
            // Reset stars
            const stars = document.querySelectorAll(".star");
            const hidden = document.getElementById("overall_qual");
            hidden.value = 6;
            stars.forEach(s => {
                s.classList.toggle("active", parseInt(s.dataset.value) <= 6);
            });
            document.getElementById("qualLabel").textContent = "6 / 10 — Above Average";
        }, 10);
    });
}

async function makePrediction() {
    const btn = document.getElementById("predictBtn");
    const btnText = btn.querySelector(".btn-text");
    const btnLoader = btn.querySelector(".btn-loader");

    // Show loading state
    btnText.style.display = "none";
    btnLoader.style.display = "inline";
    btn.disabled = true;

    // Gather form data
    const formData = {};
    const numberFields = [
        "lot_area", "lot_frontage", "gr_liv_area", "total_bsmt_sf",
        "first_flr_sf", "second_flr_sf", "full_bath", "half_bath",
        "bedroom_abvgr", "bsmt_fin_sf_1", "garage_cars", "garage_area",
        "year_built", "year_remod_add", "fireplaces", "mas_vnr_area",
        "wood_deck_sf", "open_porch_sf", "overall_qual",
    ];
    const stringFields = [
        "neighborhood", "bldg_type", "house_style", "ms_zoning",
        "exter_qual", "kitchen_qual", "bsmt_qual", "central_air",
    ];

    numberFields.forEach(field => {
        const el = document.getElementById(field);
        if (el) formData[field] = parseFloat(el.value) || 0;
    });
    stringFields.forEach(field => {
        const el = document.getElementById(field);
        if (el) formData[field] = el.value;
    });

    try {
        const resp = await fetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(formData),
        });

        if (!resp.ok) {
            const err = await resp.json();
            throw new Error(err.detail || "Prediction failed");
        }

        const data = await resp.json();
        displayResults(data, formData);
    } catch (err) {
        console.error("Prediction error:", err);
        alert(`Prediction failed: ${err.message}`);
    } finally {
        btnText.style.display = "inline";
        btnLoader.style.display = "none";
        btn.disabled = false;
    }
}

// ═══ Display Results ═══════════════════════════════════════════════════════════

function displayResults(data, formData) {
    const section = document.getElementById("resultsSection");
    section.style.display = "block";
    section.scrollIntoView({ behavior: "smooth", block: "start" });

    // Animated price counter
    animateCounter(
        document.getElementById("predictedPrice"),
        0, data.predicted_price, 1200,
        val => `$${Math.round(val).toLocaleString()}`
    );

    // Confidence range
    document.querySelector(".range-low").textContent = `$${Math.round(data.confidence_lower).toLocaleString()}`;
    document.querySelector(".range-high").textContent = `$${Math.round(data.confidence_upper).toLocaleString()}`;

    // Range bar fill (proportional within range)
    const range = data.confidence_upper - data.confidence_lower;
    const pos = ((data.predicted_price - data.confidence_lower) / range) * 100;
    document.getElementById("rangeFill").style.width = `${Math.min(pos, 100)}%`;

    // Price per sq ft
    const sqft = formData.gr_liv_area || 1;
    const pricePerSqft = data.predicted_price / sqft;
    document.getElementById("priceSqft").textContent =
        `$${pricePerSqft.toFixed(0)}/sq ft · ${sqft.toLocaleString()} sq ft living area`;

    // SHAP waterfall chart
    renderShapChart(data.top_features);
}

function animateCounter(el, start, end, duration, formatter) {
    const startTime = performance.now();
    function step(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease-out cubic
        const ease = 1 - Math.pow(1 - progress, 3);
        const current = start + (end - start) * ease;
        el.textContent = formatter(current);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

// ═══ Chart.js Defaults ═════════════════════════════════════════════════════════

Chart.defaults.color = "#94a3b8";
Chart.defaults.borderColor = "rgba(255,255,255,0.06)";
Chart.defaults.font.family = "'Inter', sans-serif";

// ═══ SHAP Waterfall Chart ══════════════════════════════════════════════════════

let shapChartInstance = null;

function renderShapChart(features) {
    if (!features || features.length === 0) return;

    const canvas = document.getElementById("shapChart");
    if (shapChartInstance) shapChartInstance.destroy();

    const labels = features.map(f => f.feature.replace(/_/g, " "));
    const values = features.map(f => f.contribution);
    const colors = values.map(v => v >= 0 ? "rgba(16, 185, 129, 0.85)" : "rgba(244, 63, 94, 0.85)");
    const borderColors = values.map(v => v >= 0 ? "#10b981" : "#f43f5e");

    shapChartInstance = new Chart(canvas, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                data: values,
                backgroundColor: colors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 4,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => {
                            const v = ctx.raw;
                            return `${v >= 0 ? "+" : ""}${v.toFixed(4)} (${v >= 0 ? "↑ increases" : "↓ decreases"} price)`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: "rgba(255,255,255,0.04)" },
                    title: { display: true, text: "SHAP Contribution", color: "#64748b" },
                },
                y: {
                    grid: { display: false },
                },
            },
        },
    });
}

// ═══ Model Info (Hero Stats) ═══════════════════════════════════════════════════

async function loadModelInfo() {
    try {
        const resp = await fetch(`${API_BASE}/model/info`);
        if (!resp.ok) return;
        const data = await resp.json();

        document.getElementById("statR2").textContent =
            data.metrics.r2 != null ? data.metrics.r2.toFixed(4) : "—";
        document.getElementById("statRMSE").textContent =
            data.metrics.rmse != null ? `$${Math.round(data.metrics.rmse).toLocaleString()}` : "—";
        document.getElementById("statModel").textContent = data.model_name || "—";
        document.getElementById("statFeatures").textContent = data.feature_count || "—";
    } catch {
        // API might not be running yet — leave defaults
    }
}

// ═══ Model Comparison Table & Chart ════════════════════════════════════════════

let comparisonChartInstance = null;

async function loadModelComparison() {
    try {
        const resp = await fetch(`${API_BASE}/model/comparison`);
        if (!resp.ok) return;
        const data = await resp.json();
        const models = data.models;
        if (!models || models.length === 0) return;

        // Build table
        const wrapper = document.getElementById("comparisonTable");
        const bestModel = models.reduce((a, b) => (a.rmse < b.rmse ? a : b));

        let html = `<table>
            <thead><tr>
                <th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAPE %</th>
            </tr></thead><tbody>`;

        models.forEach(m => {
            const isBest = m.Model === bestModel.Model;
            html += `<tr class="${isBest ? "best-model" : ""}">
                <td>${m.Model}${isBest ? " 🏆" : ""}</td>
                <td>$${Math.round(m.mae).toLocaleString()}</td>
                <td>$${Math.round(m.rmse).toLocaleString()}</td>
                <td>${m.r2.toFixed(4)}</td>
                <td>${m.mape != null ? m.mape.toFixed(2) : "—"}</td>
            </tr>`;
        });
        html += "</tbody></table>";
        wrapper.innerHTML = html;

        // Chart
        renderComparisonChart(models);
    } catch {
        // Will show skeleton if API not available
    }
}

function renderComparisonChart(models) {
    const canvas = document.getElementById("comparisonChart");
    if (comparisonChartInstance) comparisonChartInstance.destroy();

    const labels = models.map(m => m.Model);
    const r2 = models.map(m => m.r2);
    const mape = models.map(m => m.mape || 0);

    comparisonChartInstance = new Chart(canvas, {
        type: "bar",
        data: {
            labels,
            datasets: [
                {
                    label: "R² Score",
                    data: r2,
                    backgroundColor: "rgba(59, 130, 246, 0.7)",
                    borderColor: "#3b82f6",
                    borderWidth: 1,
                    borderRadius: 4,
                    yAxisID: "y1",
                },
                {
                    label: "MAPE %",
                    data: mape,
                    backgroundColor: "rgba(139, 92, 246, 0.5)",
                    borderColor: "#8b5cf6",
                    borderWidth: 1,
                    borderRadius: 4,
                    yAxisID: "y2",
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: "top" },
            },
            scales: {
                y1: {
                    type: "linear",
                    position: "left",
                    title: { display: true, text: "R² Score" },
                    grid: { color: "rgba(255,255,255,0.04)" },
                    min: 0, max: 1,
                },
                y2: {
                    type: "linear",
                    position: "right",
                    title: { display: true, text: "MAPE %" },
                    grid: { display: false },
                    min: 0,
                },
                x: {
                    grid: { display: false },
                },
            },
        },
    });
}

// ═══ Feature Importance Chart ══════════════════════════════════════════════════

let importanceChartInstance = null;

async function loadFeatureImportance() {
    try {
        const resp = await fetch(`${API_BASE}/model/features`);
        if (!resp.ok) return;
        const data = await resp.json();
        const features = data.features;
        if (!features || features.length === 0) return;

        renderImportanceChart(features.slice(0, 20));
    } catch {
        // API might not be running
    }
}

function renderImportanceChart(features) {
    const canvas = document.getElementById("importanceChart");
    if (importanceChartInstance) importanceChartInstance.destroy();

    const labels = features.map(f => f.feature_name.replace(/_/g, " "));
    const values = features.map(f => f.importance);

    // Gradient colors from blue to purple
    const colors = values.map((_, i) => {
        const ratio = i / (values.length - 1 || 1);
        const r = Math.round(59 + (139 - 59) * ratio);
        const g = Math.round(130 + (92 - 130) * ratio);
        const b = Math.round(246 + (246 - 246) * ratio);
        return `rgba(${r}, ${g}, ${b}, 0.75)`;
    });

    importanceChartInstance = new Chart(canvas, {
        type: "bar",
        data: {
            labels,
            datasets: [{
                label: "Importance",
                data: values,
                backgroundColor: colors,
                borderColor: colors.map(c => c.replace("0.75", "1")),
                borderWidth: 1,
                borderRadius: 4,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
            },
            scales: {
                x: {
                    grid: { color: "rgba(255,255,255,0.04)" },
                    title: { display: true, text: "Importance", color: "#64748b" },
                },
                y: {
                    grid: { display: false },
                },
            },
        },
    });
}
