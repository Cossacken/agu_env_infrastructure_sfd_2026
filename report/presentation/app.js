/* ==========================================================================
   Интерактивная логика презентации АГУ × Цифровая студия гойда
   Чистый Vanilla JS на верифицированных данных window.PRESENTATION_DATA
   ========================================================================== */

(function () {
  "use strict";

  const DATA = window.PRESENTATION_DATA || {};
  const slides = Array.from(document.querySelectorAll(".slide"));
  const totalSlides = slides.length;
  let currentIndex = 0;

  const progressFill = document.getElementById("progressFill");
  const slideCounter = document.getElementById("slideCounter");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const tocBtn = document.getElementById("tocBtn");
  const galleryBtn = document.getElementById("galleryBtn");
  const fullscreenBtn = document.getElementById("fullscreenBtn");
  const printBtn = document.getElementById("printBtn");
  const tocModal = document.getElementById("tocModal");
  const tocGrid = document.getElementById("tocGrid");
  const lightboxModal = document.getElementById("lightboxModal");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxIndex = document.getElementById("lightboxIndex");
  const lbPrevBtn = document.getElementById("lbPrevBtn");
  const lbNextBtn = document.getElementById("lbNextBtn");
  const gameModal = document.getElementById("gameModal");
  const gameFrame = document.getElementById("gameFrame");
  const openGameBtn = document.getElementById("openGameBtn");
  const closeGameBtn = document.getElementById("closeGameBtn");

  const fmtRu = (val, digits = 2) => {
    if (val === null || val === undefined || Number.isNaN(val)) return "-";
    const factor = Math.pow(10, digits);
    const rounded = Math.round((Number(val) + Number.EPSILON) * factor) / factor;
    return rounded.toFixed(digits).replace(".", ",");
  };

  const fmtInt = (val) => {
    if (val === null || val === undefined) return "-";
    return Number(val).toLocaleString("ru-RU");
  };

  // -------------------- 1. Навигация по слайдам --------------------
  function goToSlide(idx, updateHash = true) {
    const next = Math.max(0, Math.min(totalSlides - 1, idx));
    currentIndex = next;

    slides.forEach((sl, i) => {
      sl.classList.toggle("is-active", i === next);
      sl.classList.toggle("is-prev", i < next);
      if (i === next) sl.scrollTop = 0;
    });

    const pct = ((next + 1) / totalSlides) * 100;
    progressFill.style.width = `${pct}%`;
    slideCounter.textContent = `${String(next + 1).padStart(2, "0")} / ${String(totalSlides).padStart(2, "0")}`;
    prevBtn.disabled = next === 0;
    nextBtn.disabled = next === totalSlides - 1;

    // Обновляем подсветку в оглавлении
    tocGrid.querySelectorAll(".toc-item").forEach((btn, i) => {
      btn.classList.toggle("is-current", i === next);
    });

    // Обновляем размер интерактивной карты Leaflet при переходе на Слайд 8
    if (next === 7 && typeof ensureUfoMapReady === "function") {
      ensureUfoMapReady();
    }

    if (updateHash) {
      try {
        history.replaceState(null, "", `#slide-${next + 1}`);
      } catch (_) {}
    }
  }

  function buildToc() {
    tocGrid.innerHTML = "";
    slides.forEach((sl, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toc-item";
      const title = sl.dataset.title || `Слайд ${i + 1}`;
      btn.innerHTML = `<span class="toc-num">${String(i + 1).padStart(2, "0")}</span><span>${title}</span>`;
      btn.addEventListener("click", () => {
        goToSlide(i);
        closeModal(tocModal);
      });
      tocGrid.appendChild(btn);
    });
  }

  function openModal(el) {
    el.classList.add("is-open");
  }

  function closeModal(el) {
    el.classList.remove("is-open");
  }

  prevBtn.addEventListener("click", () => goToSlide(currentIndex - 1));
  nextBtn.addEventListener("click", () => goToSlide(currentIndex + 1));
  tocBtn.addEventListener("click", () => openModal(tocModal));
  printBtn.addEventListener("click", () => window.print());

  fullscreenBtn.addEventListener("click", () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  });

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.closeModal);
      if (target) closeModal(target);
    });
  });

  function openGame() {
    if (!gameModal || !gameFrame) return;
    gameFrame.src = "game/index.html";
    openModal(gameModal);
    gameFrame.onload = () => {
      try {
        gameFrame.contentWindow?.focus();
      } catch (_) {}
    };
  }

  function closeGame() {
    if (!gameModal || !gameFrame) return;
    closeModal(gameModal);
    gameFrame.src = "about:blank";
  }

  if (openGameBtn) openGameBtn.addEventListener("click", openGame);
  if (closeGameBtn) closeGameBtn.addEventListener("click", closeGame);
  if (gameModal) {
    gameModal.addEventListener("click", (e) => {
      if (e.target === gameModal) closeGame();
    });
  }

  [tocModal, lightboxModal].forEach((backdrop) => {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeModal(backdrop);
    });
  });

  // Клавиатура для защиты на проекторе
  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const isInput = ["INPUT", "SELECT", "TEXTAREA"].includes(tag);

    if (e.key === "Escape") {
      closeModal(tocModal);
      closeModal(lightboxModal);
      closeGame();
      const mp = document.getElementById("h3MapPane");
      const eb = document.getElementById("mapExpandBtn");
      if (mp && mp.classList.contains("is-expanded")) {
        mp.classList.remove("is-expanded");
        if (eb) eb.textContent = "⛶";
        setTimeout(() => { if (ufoMap) ufoMap.invalidateSize(); }, 120);
      }
      return;
    }

    if (gameModal && gameModal.classList.contains("is-open")) {
      return;
    }

    if (lightboxModal.classList.contains("is-open")) {
      if (e.key === "ArrowRight") showLightboxAt(currentFigIdx + 1);
      if (e.key === "ArrowLeft") showLightboxAt(currentFigIdx - 1);
      return;
    }

    if (isInput) return;

    if (e.key === "ArrowRight" || e.key === "PageDown" || (e.key === " " && !e.shiftKey)) {
      e.preventDefault();
      goToSlide(currentIndex + 1);
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      goToSlide(currentIndex - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      goToSlide(0);
    } else if (e.key === "End") {
      e.preventDefault();
      goToSlide(totalSlides - 1);
    } else if (e.key === "f" || e.key === "F" || e.key === "а" || e.key === "А") {
      fullscreenBtn.click();
    } else if (e.key === "m" || e.key === "M" || e.key === "o" || e.key === "O") {
      if (tocModal.classList.contains("is-open")) closeModal(tocModal);
      else openModal(tocModal);
    }
  });

  // Свайп на тач-экранах
  let touchStartX = 0;
  let touchStartY = 0;
  document.addEventListener("touchstart", (e) => {
    if (e.target && e.target.closest && e.target.closest("#ufoInteractiveMap")) {
      touchStartX = null;
      return;
    }
    if (e.touches.length === 1) {
      touchStartX = e.touches[0].clientX;
      touchStartY = e.touches[0].clientY;
    }
  }, { passive: true });

  document.addEventListener("touchend", (e) => {
    if (touchStartX === null || !e.changedTouches.length) return;
    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy) * 1.4) {
      if (dx < 0) goToSlide(currentIndex + 1);
      else goToSlide(currentIndex - 1);
    }
  }, { passive: true });

  // -------------------- 2. Лайтбокс и галерея 15 графиков --------------------
  const figuresList = DATA.figures || [];
  let currentFigIdx = 0;

  function showLightboxAt(idx) {
    if (!figuresList.length) return;
    currentFigIdx = (idx + figuresList.length) % figuresList.length;
    const item = figuresList[currentFigIdx];
    lightboxImg.src = item.file;
    lightboxImg.alt = item.caption;
    lightboxTitle.textContent = item.caption;
    lightboxIndex.textContent = `${currentFigIdx + 1} / ${figuresList.length}`;
    openModal(lightboxModal);
  }

  document.querySelectorAll(".fig-card[data-figure]").forEach((card) => {
    card.addEventListener("click", () => {
      const targetFile = card.dataset.figure;
      const foundIdx = figuresList.findIndex((f) => f.file === targetFile);
      if (foundIdx >= 0) {
        showLightboxAt(foundIdx);
      } else {
        lightboxImg.src = targetFile;
        lightboxTitle.textContent = card.dataset.caption || "График";
        lightboxIndex.textContent = "";
        openModal(lightboxModal);
      }
    });
  });

  galleryBtn.addEventListener("click", () => showLightboxAt(0));
  lbPrevBtn.addEventListener("click", () => showLightboxAt(currentFigIdx - 1));
  lbNextBtn.addEventListener("click", () => showLightboxAt(currentFigIdx + 1));

  // -------------------- 3. Слайд 4: Калькулятор TCO ЮФО --------------------
  const ufoProfiles = DATA.ufo_profile || [];
  const shortRegionNames = {
    "Республика Адыгея": "Адыгея",
    "Краснодарский край": "Кубань",
    "Ростовская область": "Ростов",
    "Волгоградская область": "Волгоград",
    "Астраханская область": "Астрахань",
    "Республика Калмыкия": "Калмыкия",
    "Республика Крым": "Крым",
    "Севастополь": "Севастополь",
  };

  let tcoRegion = "Республика Адыгея";
  let tcoTier = "t1";

  function initTcoCalculator() {
    const pillsWrap = document.getElementById("tcoRegionPills");
    const tierSwitch = document.getElementById("tcoTierSwitch");
    const evSlider = document.getElementById("evConsSlider");
    const iceSlider = document.getElementById("iceConsSlider");
    if (!pillsWrap || !ufoProfiles.length) return;

    ufoProfiles.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "region-pill" + (p.region_name === tcoRegion ? " is-active" : "");
      btn.textContent = shortRegionNames[p.region_name] || p.region_name;
      btn.dataset.region = p.region_name;
      btn.addEventListener("click", () => {
        tcoRegion = p.region_name;
        pillsWrap.querySelectorAll(".region-pill").forEach((b) =>
          b.classList.toggle("is-active", b.dataset.region === tcoRegion)
        );
        renderTco();
      });
      pillsWrap.appendChild(btn);
    });

    tierSwitch.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        tcoTier = btn.dataset.tier;
        tierSwitch.querySelectorAll(".seg-btn").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        renderTco();
      });
    });

    evSlider.addEventListener("input", renderTco);
    iceSlider.addEventListener("input", renderTco);
    renderTco();
  }

  function renderTco() {
    const prof = ufoProfiles.find((p) => p.region_name === tcoRegion) || ufoProfiles[0];
    if (!prof) return;

    const evCons = parseFloat(document.getElementById("evConsSlider").value);
    const iceCons = parseFloat(document.getElementById("iceConsSlider").value);
    document.getElementById("evConsVal").textContent = evCons.toFixed(0);
    document.getElementById("iceConsVal").textContent = iceCons.toFixed(1).replace(".", ",");

    const t1 = prof.elec_tier1_rub_kwh_oct2026 || prof.reg_elec_tariff_rub;
    const t2 = prof.elec_tier2_rub_kwh_oct2026;
    const t3 = prof.elec_tier3_rub_kwh_oct2026;
    const pubRate = 20.0;

    let activeRate = t1;
    let activeLabel = `ЭМ (1-й диап., ${fmtRu(t1)} ₽)`;
    let fallbackNote = "";

    if (tcoTier === "t2") {
      if (t2) {
        activeRate = t2;
        activeLabel = `ЭМ (2-й диап., ${fmtRu(t2)} ₽)`;
      } else {
        activeRate = t1;
        activeLabel = `ЭМ (базовый, ${fmtRu(t1)} ₽)`;
        fallbackNote = "В данном субъекте официальный 2-й диапазон не опубликован в открытом срезе - использован базовый тариф. ";
      }
    } else if (tcoTier === "t3") {
      if (t3) {
        activeRate = t3;
        activeLabel = `ЭМ (3-й диап., ${fmtRu(t3)} ₽)`;
      } else if (t2) {
        activeRate = t2;
        activeLabel = `ЭМ (сверх лим., ${fmtRu(t2)} ₽)`;
        fallbackNote = "Для субъекта показан сверхлимитный тариф 2-го диапазона (3-й не выделен). ";
      } else {
        activeRate = t1;
        activeLabel = `ЭМ (базовый, ${fmtRu(t1)} ₽)`;
        fallbackNote = "В данном субъекте дифференцированный 3-й диапазон не выделен - использован базовый тариф. ";
      }
    } else if (tcoTier === "pub") {
      activeRate = pubRate;
      activeLabel = "ЭМ (быстрая ЭЗС, 20 ₽)";
    }

    const costEv = evCons * activeRate;
    const costPub = evCons * pubRate;
    const costIce = iceCons * prof.reg_ai95_rub;
    const ratio = costIce / costEv;
    const annualSave = (costIce - costEv) * 150; // 15 000 км = 150 × 100 км

    const maxBar = Math.max(costIce, costPub, costEv, 1200);
    const barsEl = document.getElementById("tcoBars");
    barsEl.innerHTML = `
      <div class="bar-row">
        <span class="bar-row__label">${activeLabel}</span>
        <div class="bar-track"><div class="bar-fill bar-fill--teal" style="width:${(costEv / maxBar) * 100}%"></div></div>
        <span class="bar-row__val">${fmtRu(costEv, 0)} ₽</span>
      </div>
      <div class="bar-row">
        <span class="bar-row__label">Публичная DC (20 ₽)</span>
        <div class="bar-track"><div class="bar-fill bar-fill--amber" style="width:${(costPub / maxBar) * 100}%"></div></div>
        <span class="bar-row__val">${fmtRu(costPub, 0)} ₽</span>
      </div>
      <div class="bar-row">
        <span class="bar-row__label">ДВС АИ-95 (${fmtRu(prof.reg_ai95_rub)} ₽/л)</span>
        <div class="bar-track"><div class="bar-fill bar-fill--crimson" style="width:${(costIce / maxBar) * 100}%"></div></div>
        <span class="bar-row__val">${fmtRu(costIce, 0)} ₽</span>
      </div>
    `;

    const lim = prof.elec_tier1_limit_kwh_month
      ? `${fmtInt(prof.elec_tier1_limit_kwh_month)} кВт·ч`
      : "нет лимита";

    document.getElementById("tcoSummary").innerHTML = `
      <div class="mini-stat">
        <div class="mini-stat__label">Выгода ЭМ vs АИ-95</div>
        <div class="mini-stat__val mini-stat__val--green">${fmtRu(ratio, 2)}×</div>
      </div>
      <div class="mini-stat">
        <div class="mini-stat__label">Экономия / 15 тыс. км</div>
        <div class="mini-stat__val">${fmtInt(Math.round(annualSave))} ₽</div>
      </div>
      <div class="mini-stat">
        <div class="mini-stat__label">Порог 1-го диапазона</div>
        <div class="mini-stat__val ${prof.elec_tier1_limit_kwh_month && prof.elec_tier1_limit_kwh_month <= 400 ? "mini-stat__val--crimson" : ""}">${lim}</div>
      </div>
    `;

    document.getElementById("tcoNote").innerHTML =
      `<strong>${prof.region_name}</strong> - ${fallbackNote}${prof.tariff_note}. <span style="color:#475569;">Налог 2026 - ${prof.tax_exemption_2026}.</span>`;
  }

  // -------------------- 4. Слайд 5: Интерактивный бенчмарк 6 ИИ --------------------
  let benchScheme = "kfold";
  let benchMetric = "rmse";

  const benchDisplayNames = {
    Gemini: "Gemini",
    Claude: "Claude",
    DeepSeek: "DeepSeek",
    GPT: "GPT",
    GigaChat: "GigaChat",
    Kimi: "Kimi",
    Ensemble_RidgeCV_Stacking: "RidgeCV Stacking",
    Ensemble_Weighted_Blend: "Weighted Blend",
    Ensemble_Simple_Blend: "Simple Blend (1/6)",
  };

  function initBenchmark() {
    const schemeSw = document.getElementById("benchSchemeSwitch");
    const metricSw = document.getElementById("benchMetricSwitch");
    if (!schemeSw || !metricSw) return;

    schemeSw.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        benchScheme = btn.dataset.scheme;
        schemeSw.querySelectorAll(".seg-btn").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        renderBenchmark();
      });
    });

    metricSw.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        benchMetric = btn.dataset.metric;
        metricSw.querySelectorAll(".seg-btn").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        renderBenchmark();
      });
    });

    renderBenchmark();
  }

  function renderBenchmark() {
    const rows = (DATA.benchmark || []).slice();
    const key = `${benchScheme}_${benchMetric}`;
    const r2Key = `${benchScheme}_r2`;
    const isHigherBetter = benchMetric === "r2";

    rows.sort((a, b) => (isHigherBetter ? b[key] - a[key] : a[key] - b[key]));

    const vals = rows.map((r) => r[key]);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);

    const listEl = document.getElementById("benchList");
    listEl.innerHTML = rows
      .map((r, idx) => {
        const isEns = r.model_name.startsWith("Ensemble_");
        const isLeader = idx === 0;
        const val = r[key];
        // Длина полосы: при ошибке чем меньше — тем короче, но чтобы разница была читаема
        let widthPct;
        if (isHigherBetter) {
          widthPct = Math.max(25, ((val - 0.5) / (0.8 - 0.5)) * 100);
        } else {
          widthPct = Math.max(25, (val / maxV) * 100);
        }
        const barClass = isLeader
          ? "bar-fill--teal"
          : isEns
          ? "bar-fill--blue"
          : "bar-fill--slate";

        const badge = isLeader
          ? `<span class="bench-tag bench-tag--star">★ #1</span>`
          : isEns
          ? `<span class="bench-tag">Анс.</span>`
          : "";

        return `
          <div class="bench-row ${isEns ? "is-ensemble" : ""} ${isLeader ? "is-leader" : ""}" title="${r.model_family}">
            <span class="bench-name">${benchDisplayNames[r.model_name] || r.model_name} ${badge}</span>
            <div class="bar-track" style="height:16px;">
              <div class="bar-fill ${barClass}" style="width:${Math.min(100, widthPct).toFixed(1)}%"></div>
            </div>
            <span class="bench-metric-main">${fmtRu(val, 4)}</span>
            <span class="bench-metric-sub">R² ${fmtRu(r[r2Key], 3)}</span>
          </div>
        `;
      })
      .join("");

    // Инсайт внизу
    const leader = rows[0];
    const insightEl = document.getElementById("benchInsight");
    const metricLabel = benchMetric.toUpperCase();
    const schemeLabel = benchScheme === "kfold" ? "KFold(5)" : "GroupKFold(5)";

    if (benchMetric === "mae" || benchMetric === "medae") {
      insightEl.innerHTML = `<strong>Победа ансамбля (${schemeLabel}, ${metricLabel})</strong> - <strong>RidgeCV Stacking</strong> (${fmtRu(leader[key], 4)}) превзошёл <strong>все 6 самостоятельных моделей</strong> на обоих протоколах валидации!`;
    } else if (benchScheme === "kfold") {
      insightEl.innerHTML = `<strong>Паритет по ${metricLabel} на KFold(5)</strong> - лидирует <strong>Gemini</strong> (${fmtRu(leader[key], 4)}), но <strong>RidgeCV Stacking</strong> (${fmtRu(rows.find((x) => x.model_name === "Ensemble_RidgeCV_Stacking")[key], 4)}) статистически неотличим (<span class="mono">p_boot = 0,72</span>) при меньшем разбросе по фолдам.`;
    } else {
      insightEl.innerHTML = `<strong>Пространственный тест GroupKFold(5)</strong> - отказ от сырых координат вывел <strong>Claude</strong> в лидеры (${fmtRu(leader[key], 4)}), тогда как <strong>DeepSeek</strong> просел до <span class="mono">RMSE = 0,7595</span>; мета-ансамбли удерживают стабильные <span class="mono">0,665-0,670</span>.`;
    }

    // Обновляем блок весов Weighted Blend
    const wGrid = document.getElementById("weightsGrid");
    document.getElementById("weightsSchemeLabel").textContent = schemeLabel;
    const wKey = benchScheme === "kfold" ? "wblend_kfold_mean" : "wblend_group_mean";
    const weights = (DATA.weights || []).slice().sort((a, b) => b[wKey] - a[wKey]);
    wGrid.innerHTML = weights
      .map((w) => {
        const pct = (w[wKey] * 100);
        const cls = w.model === "DeepSeek" && benchScheme === "group" ? "bar-fill--crimson" : "bar-fill--blue";
        return `
          <div class="weight-row">
            <span style="font-weight:600; color:var(--agu-navy);">${w.model}</span>
            <div class="bar-track" style="height:14px;">
              <div class="bar-fill ${cls}" style="width:${Math.max(2, (pct / 35) * 100).toFixed(1)}%"></div>
            </div>
            <span class="mono" style="text-align:right; font-weight:700;">${fmtRu(pct, 1)}%</span>
          </div>
        `;
      })
      .join("");
  }

  // -------------------- 5. Слайд 6: H1 Ablation + Group SHAP --------------------
  let ablScheme = "kfold";

  function initH1Slide() {
    const sw = document.getElementById("ablationSwitch");
    if (sw) {
      sw.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          ablScheme = btn.dataset.scheme;
          sw.querySelectorAll(".seg-btn").forEach((b) =>
            b.classList.toggle("is-active", b === btn)
          );
          renderAblation();
        });
      });
    }
    renderAblation();
    renderShapGroups();
  }

  function renderAblation() {
    const rows = (DATA.ablation || []).filter((r) => r.algorithm === "CatBoostRegressor");
    const r2Key = `${ablScheme}_r2`;
    const rmseKey = `${ablScheme}_rmse`;
    const formatAblLabel = (raw) => {
      if (raw.includes("Набор A")) return "A - Энергетика + климат (9)";
      if (raw.includes("Набор B + Экономика")) return "B + Экономика (29)";
      if (raw.includes("Набор B + Право")) return "B + Право (26)";
      if (raw.includes("Набор C")) return "C - Полный набор (37)";
      if (raw.includes("Набор B")) return "B - + Масштаб города (18)";
      return raw;
    };

    const el = document.getElementById("ablationBars");
    if (!el) return;
    el.innerHTML = rows
      .map((r, i) => {
        const val = r[r2Key];
        const cls = i === 0 ? "bar-fill--crimson" : i === rows.length - 1 ? "bar-fill--teal" : "bar-fill--blue";
        return `
          <div class="bar-row bar-row--ablation">
            <span class="bar-row__label" title="${r.feature_set}">${formatAblLabel(r.feature_set)}</span>
            <div class="bar-track" style="height:19px;">
              <div class="bar-fill ${cls}" style="width:${Math.max(8, val * 100).toFixed(1)}%"></div>
            </div>
            <span class="bar-row__val">R² ${fmtRu(val, 3)} <span style="color:var(--muted); font-weight:500;">(${fmtRu(r[rmseKey], 2)})</span></span>
          </div>
        `;
      })
      .join("");
  }

  function renderShapGroups() {
    const groups = DATA.shap_groups || [];
    const colors = {
      city_scale_geo: "#165184",
      economy: "#0d9488",
      legal: "#b00b0b",
      energy_climate: "#d97706",
    };
    const ordered = ["city_scale_geo", "economy", "legal", "energy_climate"]
      .map((g) => groups.find((x) => x.group === g))
      .filter(Boolean);

    const stackEl = document.getElementById("shapStackBar");
    const legEl = document.getElementById("shapLegend");
    if (!stackEl || !legEl) return;

    stackEl.innerHTML = ordered
      .map(
        (g) =>
          `<div class="shap-seg" style="width:${g.share_pct}%; background:${colors[g.group]};" title="${g.group_ru} - ${fmtRu(g.share_pct, 2)}%">${fmtRu(g.share_pct, 1)}%</div>`
      )
      .join("");

    legEl.innerHTML = ordered
      .map(
        (g) => `
          <div class="legend-item">
            <span class="legend-dot" style="background:${colors[g.group]};"></span>
            <div>
              <strong>${g.group_ru}</strong><br />
              <span class="mono" style="color:var(--agu-navy); font-weight:700;">${fmtRu(g.share_pct, 2)}%</span>
              <span class="muted"> (${g.n_features} призн.)</span>
            </div>
          </div>
        `
      )
      .join("");
  }

  // -------------------- 6. Слайд 7: Таблица Манна–Уитни (H2) --------------------
  function initH2Table() {
    const tbody = document.querySelector("#h2TestsTable tbody");
    if (!tbody) return;
    const rows = (DATA.eda_tests || []).filter((r) =>
      ["H2a", "H2d", "H2e", "H2f", "H2g"].some((k) => String(r["Сравнение"]).startsWith(k))
    );
    const shortTitles = {
      H2a: "1-я волна 3835-р vs Вне пилота (РФ)",
      H2d: "Полная налог. льгота (0 ₽) vs Нет льготы",
      H2e: "Частичная льгота (≤150 л.с.) vs Нет льготы",
      H2f: "Наличие трасс ГК «Автодор» vs Нет",
      H2g: "Коридор М-4 «Дон» ≤25 км vs Вне М-4 (ЮФО)",
    };

    tbody.innerHTML = rows
      .map((r) => {
        const code = String(r["Сравнение"]).slice(0, 3);
        const p = r.p_value;
        const sig = p < 0.05;
        const pStr = p < 0.001 ? p.toExponential(1).replace(".", ",") : fmtRu(p, 3);
        return `
          <tr>
            <td><strong>${shortTitles[code] || r["Сравнение"]}</strong></td>
            <td class="num">${r.n_группа_1} / ${r.n_группа_0}</td>
            <td class="num">${pStr}</td>
            <td class="num">${fmtRu(r["Эффект_r"], 3)}</td>
            <td><span class="pill ${sig ? "pill--green" : "pill--red"}">${sig ? "Значимо" : "Не значимо"}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  // -------------------- 7. Слайд 8: Таблица 96 городов ЮФО + Интерактивная карта Leaflet --------------------
  let ufoCvMode = "kf";
  let ufoMap = null;
  let ufoCitiesLayer = null;
  let ufoEzsLayer = null;
  let ufoM4Layer = null;
  let cityMarkerIndex = new Map();
  let lastFilteredCities = [];
  const UFO_DEFAULT_BOUNDS = [[43.35, 33.4], [50.4, 48.35]];
  const UFO_DEFAULT_CENTER = [46.5, 40.9];
  const UFO_DEFAULT_ZOOM = 5.5;

  function ensureUfoMapReady() {
    if (typeof window.L === "undefined") return;
    const host = document.getElementById("ufoInteractiveMap");
    if (!host) return;

    if (!ufoMap) {
      ufoMap = L.map(host, {
        center: UFO_DEFAULT_CENTER,
        zoom: UFO_DEFAULT_ZOOM,
        zoomSnap: 0.25,
        minZoom: 4.5,
        maxZoom: 16,
        zoomControl: true,
        scrollWheelZoom: true,
      });
      ufoMap.fitBounds(UFO_DEFAULT_BOUNDS, { padding: [12, 12] });

      const osmStandard = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 18,
        attribution: "&copy; OpenStreetMap",
      });

      const topoLayer = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
        maxZoom: 17,
        attribution: "&copy; OpenTopoMap (SRTM), &copy; OpenStreetMap",
      });

      const cartoLight = L.tileLayer("https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png", {
        maxZoom: 19,
        subdomains: "abcd",
        attribution: "&copy; OpenStreetMap &copy; CARTO",
      });

      osmStandard.addTo(ufoMap);

      ufoM4Layer = L.layerGroup().addTo(ufoMap);
      ufoCitiesLayer = L.layerGroup().addTo(ufoMap);
      ufoEzsLayer = L.layerGroup().addTo(ufoMap);

      // Коридор трассы М-4 «Дон»
      const m4Pts = DATA.m4_waypoints || [];
      if (m4Pts.length) {
        L.polyline(m4Pts, {
          color: "#ea580c",
          weight: 3.5,
          opacity: 0.85,
          dashArray: "8 5",
        })
          .bindPopup("<strong>Федеральная трасса М-4 «Дон»</strong><br/>Ключевой транзитный коридор ЮФО (Москва - Ростов - Краснодар - Адыгейск - Новороссийск).")
          .addTo(ufoM4Layer);
      }

      // 103 реальные ЭЗС ЮФО (OSM)
      const dcIcon = L.divIcon({
        className: "",
        html: '<div class="ezs-dc-pin"></div>',
        iconSize: [11, 11],
        iconAnchor: [5, 5],
      });

      (DATA.ufo_ezs || []).forEach((st) => {
        const connectors = [];
        if (st.ccs) connectors.push("CCS2");
        if (st.chademo) connectors.push("CHAdeMO");
        if (st.gbt) connectors.push("GB/T");
        if (st.type2) connectors.push("Type 2");

        const title = st.name || (st.dc ? "Быстрая DC ЭЗС (OSM)" : "Публичная AC ЭЗС (OSM)");
        const popupHtml = `
          <div>
            <strong>${st.dc ? "⚡ " : "🔌 "}${title}</strong><br/>
            <span style="color:#475569;">${st.region} • рядом ${st.city} (${fmtRu(st.dist_city_km, 1)} км)</span><br/>
            <b>Тип</b> - ${st.dc ? '<span style="color:#0d9488;font-weight:700;">Быстрая DC</span>' : "AC / стандартная"}
            ${st.power_kw ? ` • <b>${fmtRu(st.power_kw, 0)} кВт</b>` : ""}
            ${st.capacity ? ` • портов <b>${st.capacity}</b>` : ""}<br/>
            ${connectors.length ? `<b>Коннекторы</b> - ${connectors.join(", ")}<br/>` : ""}
            ${st.operator ? `<b>Оператор</b> - ${st.operator}<br/>` : ""}
            <span style="font-size:11px;color:#64748b;">До трассы М-4 «Дон» - ${fmtRu(st.dist_m4_km, 1)} км</span>
          </div>
        `;

        if (st.dc) {
          L.marker([st.lat, st.lon], { icon: dcIcon, zIndexOffset: 200 })
            .bindPopup(popupHtml)
            .addTo(ufoEzsLayer);
        } else {
          L.circleMarker([st.lat, st.lon], {
            radius: 4,
            fillColor: "#165184",
            color: "#ffffff",
            weight: 1.2,
            fillOpacity: 0.9,
          })
            .bindPopup(popupHtml)
            .addTo(ufoEzsLayer);
        }
      });

      L.control
        .layers(
          {
            "OSM (границы, дороги, реки)": osmStandard,
            "Топо (горы, реки, моря)": topoLayer,
            "Светлая (Carto)": cartoLight,
          },
          {
            "96 городов ЮФО (OOF)": ufoCitiesLayer,
            "103 ЭЗС ЮФО (DC / AC)": ufoEzsLayer,
            "Трасса М-4 «Дон»": ufoM4Layer,
          },
          { position: "topright", collapsed: true }
        )
        .addTo(ufoMap);

      L.control.scale({ imperial: false, position: "bottomleft" }).addTo(ufoMap);

      renderUfoMapCities(lastFilteredCities, false);
    }

    setTimeout(() => {
      if (ufoMap) ufoMap.invalidateSize();
    }, 120);
  }

  function renderUfoMapCities(list, fitBounds) {
    if (!ufoMap || !ufoCitiesLayer) return;
    ufoCitiesLayer.clearLayers();
    cityMarkerIndex.clear();

    const predKey = ufoCvMode === "kf" ? "pred_kf" : "pred_gkf";
    const zKey = ufoCvMode === "kf" ? "z_kf" : "z_gkf";
    const cvLabel = ufoCvMode === "kf" ? "KFold" : "GroupKFold";
    const boundsPts = [];

    list.forEach((c) => {
      if (!c.lat || !c.lon) return;
      const z = c[zKey];
      const fill =
        z <= -1.0 ? "#dc2626" : z <= -0.4 ? "#ea580c" : z >= 0.4 ? "#059669" : "#64748b";
      const radius = Math.max(5, Math.min(14, 3.6 + Math.log10(Math.max(10000, c.pop)) * 1.45));

      const marker = L.circleMarker([c.lat, c.lon], {
        radius,
        fillColor: fill,
        color: c.region === "Республика Адыгея" ? "#0f172a" : "#ffffff",
        weight: c.capital || c.region === "Республика Адыгея" ? 2.2 : 1.4,
        fillOpacity: 0.85,
      });

      const zTxt = `${z > 0 ? "+" : ""}${fmtRu(z, 2)}`;
      marker.bindPopup(`
        <div>
          <strong>${c.city}${c.capital ? " ★" : ""}</strong><br/>
          <span style="color:#475569;">${c.region}</span><br/>
          <b>Население</b> - ${fmtInt(c.pop)} чел.<br/>
          <b>ЭЗС (OSM 15 км)</b> - <b>${c.ezs}</b> шт. vs прогноз (${cvLabel}) <b>${fmtRu(c[predKey], 2)}</b><br/>
          <b>z-остаток</b> - <span style="font-weight:700;color:${fill};">${zTxt}</span><br/>
          <span style="font-size:11px;color:#64748b;">Кластер - ${c.cluster_name}</span>
        </div>
      `);
      marker.bindTooltip(`${c.city} (${zTxt})`, { direction: "top", offset: [0, -radius] });
      marker.addTo(ufoCitiesLayer);
      cityMarkerIndex.set(`${c.city}|${c.region}`, marker);
      boundsPts.push([c.lat, c.lon]);
    });

    if (fitBounds && boundsPts.length) {
      if (boundsPts.length === 1) {
        ufoMap.flyTo(boundsPts[0], 10, { duration: 0.65 });
      } else {
        ufoMap.flyToBounds(boundsPts, { padding: [36, 36], maxZoom: 10, duration: 0.65 });
      }
    }
  }

  function initUfoTable() {
    const regSel = document.getElementById("ufoRegionFilter");
    const statSel = document.getElementById("ufoStatusFilter");
    const searchInp = document.getElementById("ufoSearchInput");
    const cvSw = document.getElementById("ufoCvSwitch");
    const viewTabs = document.getElementById("h3ViewTabs");
    const mapPane = document.getElementById("h3MapPane");
    const figCard = document.getElementById("h3FigCard");
    const figImg = document.getElementById("h3FigImg");
    const figCap = document.getElementById("h3FigCap");
    const mapActionBtns = document.getElementById("mapActionBtns");
    const resetBtn = document.getElementById("mapResetBtn");
    const expandBtn = document.getElementById("mapExpandBtn");
    if (!regSel) return;

    const cities = DATA.ufo_cities || [];
    const regions = Array.from(new Set(cities.map((c) => c.region))).sort();
    regions.forEach((reg) => {
      const cnt = cities.filter((c) => c.region === reg).length;
      const opt = document.createElement("option");
      opt.value = reg;
      opt.textContent = `${reg} (${cnt})`;
      regSel.appendChild(opt);
    });

    regSel.addEventListener("change", () => renderUfoTable(true));
    statSel.addEventListener("change", () => renderUfoTable(true));
    searchInp.addEventListener("input", () => renderUfoTable(false));

    cvSw.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        ufoCvMode = btn.dataset.cv;
        cvSw.querySelectorAll(".seg-btn").forEach((b) =>
          b.classList.toggle("is-active", b === btn)
        );
        renderUfoTable(false);
      });
    });

    // Переключение: Интерактивная карта ↔ Рис. 14 ↔ Рис. 7
    if (viewTabs) {
      viewTabs.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          viewTabs.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
          const v = btn.dataset.view;
          if (v === "map") {
            mapPane.style.display = "flex";
            figCard.style.display = "none";
            if (mapActionBtns) mapActionBtns.style.display = "flex";
            ensureUfoMapReady();
          } else {
            mapPane.classList.remove("is-expanded");
            mapPane.style.display = "none";
            figCard.style.display = "flex";
            if (mapActionBtns) mapActionBtns.style.display = "none";
            const is14 = v === "fig14";
            const src = is14 ? "assets/figures/14_h3_ufo_oof_residuals.png" : "assets/figures/07_ufo_geo_map_ezs_m4.png";
            const cap = is14
              ? "Рис. 14. Рейтинг дефицитных и профицитных городов ЮФО по OOF-остаткам"
              : "Рис. 7. Географическая карта ЭЗС ЮФО и коридора трассы М-4 «Дон»";
            figImg.src = src;
            figImg.alt = cap;
            figCard.dataset.figure = src;
            figCard.dataset.caption = cap;
            figCap.textContent = cap;
          }
        });
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        if (ufoMap) ufoMap.flyToBounds(UFO_DEFAULT_BOUNDS, { padding: [12, 12], duration: 0.6 });
      });
    }

    if (expandBtn) {
      expandBtn.addEventListener("click", () => {
        const expanded = mapPane.classList.toggle("is-expanded");
        expandBtn.textContent = expanded ? "✕ Свернуть" : "⛶";
        setTimeout(() => {
          if (ufoMap) ufoMap.invalidateSize();
        }, 120);
      });
    }

    renderUfoTable(false);
  }

  function renderUfoTable(shouldFitMap = false) {
    const reg = document.getElementById("ufoRegionFilter").value;
    const stat = document.getElementById("ufoStatusFilter").value;
    const q = document.getElementById("ufoSearchInput").value.trim().toLowerCase();
    const tbody = document.querySelector("#ufoTable tbody");
    const note = document.getElementById("ufoCountNote");

    const predKey = ufoCvMode === "kf" ? "pred_kf" : "pred_gkf";
    const zKey = ufoCvMode === "kf" ? "z_kf" : "z_gkf";

    let list = (DATA.ufo_cities || []).filter((c) => {
      if (reg !== "all" && c.region !== reg) return false;
      if (q && !c.city.toLowerCase().includes(q) && !c.region.toLowerCase().includes(q)) return false;
      const z = c[zKey];
      if (stat === "strong_def" && z > -1.0) return false;
      if (stat === "mod_def" && !(z <= -0.4 && z > -1.0)) return false;
      if (stat === "prof" && z < 0.4) return false;
      return true;
    });

    list.sort((a, b) => a[zKey] - b[zKey]);
    lastFilteredCities = list;

    tbody.innerHTML = list
      .map((c) => {
        const z = c[zKey];
        const cls =
          z <= -1.0
            ? "z-badge--strong-def"
            : z <= -0.4
            ? "z-badge--mod-def"
            : z >= 0.4
            ? "z-badge--prof"
            : "z-badge--norm";
        const zTxt = `${z > 0 ? "+" : ""}${fmtRu(z, 2)}`;
        const isAdyg = c.region === "Республика Адыгея";
        return `
          <tr class="is-clickable" data-city-key="${c.city}|${c.region}" data-lat="${c.lat}" data-lon="${c.lon}" style="${isAdyg ? "background:#fff7ed;" : ""}">
            <td><strong>${c.city}</strong>${c.capital ? " ★" : ""}${c.m4 ? ' <span class="pill pill--blue" style="padding:0 5px; font-size:10px;">М-4</span>' : ""}</td>
            <td>${shortRegionNames[c.region] || c.region}</td>
            <td class="num">${fmtInt(Math.round(c.pop / 1000))} т.</td>
            <td class="num"><strong>${c.ezs}</strong></td>
            <td class="num">${fmtRu(c[predKey], 2)}</td>
            <td class="num"><span class="z-badge ${cls}">${zTxt}</span></td>
          </tr>
        `;
      })
      .join("");

    // Клик по строке города -> плавный перелёт на интерактивной карте + popup
    tbody.querySelectorAll("tr.is-clickable").forEach((tr) => {
      tr.addEventListener("click", () => {
        tbody.querySelectorAll("tr.is-map-selected").forEach((r) => r.classList.remove("is-map-selected"));
        tr.classList.add("is-map-selected");
        const mapTab = document.querySelector('#h3ViewTabs .seg-btn[data-view="map"]');
        if (mapTab && !mapTab.classList.contains("is-active")) {
          mapTab.click();
        }
        ensureUfoMapReady();
        const lat = parseFloat(tr.dataset.lat);
        const lon = parseFloat(tr.dataset.lon);
        const key = tr.dataset.cityKey;
        if (ufoMap && !Number.isNaN(lat) && !Number.isNaN(lon)) {
          if (window.innerWidth <= 1024) {
            const mp = document.getElementById("h3MapPane");
            mp?.scrollIntoView({ behavior: "smooth", block: "nearest" });
          }
          ufoMap.flyTo([lat, lon], 10, { duration: 0.7 });
          const mk = cityMarkerIndex.get(key);
          if (mk) {
            setTimeout(() => mk.openPopup(), 350);
          }
        }
      });
    });

    note.textContent = `Показано городов - ${list.length} из 96 (клик по городу → фокус на карте; ★ - столица, оранжевым - Адыгея).`;

    if (ufoMap) {
      renderUfoMapCities(list, shouldFitMap && (reg !== "all" || stat !== "all"));
      if (shouldFitMap && reg === "all" && stat === "all") {
        ufoMap.flyToBounds(UFO_DEFAULT_BOUNDS, { padding: [12, 12], duration: 0.6 });
      }
    }
  }

  // -------------------- 8. Слайд 9: Кластеры K=5 (сетка 2×3: 5 карточек + 6-я карточка стратегии) --------------------
  const clusterStrategies = {
    3: "<strong>Кластер 3 - Крупные хабы и лидеры (профицит)</strong> - переход от наращивания числа медленных AC к установке сверхбыстрых DC-хабов (≥ 150 кВт), балансировка пиковых летних нагрузок на курортах (Сочи, Анапа) и развитие умной зарядки в МКД.",
    0: "<strong>Кластер 0 - Коридор М-4 и крупные дефицитники</strong> - приоритет №1 для субсидий 3835-р! Размещение быстрых DC-станций в Ростове-на-Дону, Астрахани, Шахтах, Армавире и узле Адыгейска обеспечит наивысшую окупаемость трафика.",
    2: "<strong>Кластер 2 - Кубанский кластер (макс. льготы, высокий тариф)</strong> - высокий тариф 8,31 ₽/кВт·ч и урезанный лимит налога ≤ 150 л.с. тормозят спрос в средних городах; ключевая мера - реформа порога налога и ночные тарифы.",
    4: "<strong>Кластер 4 - Крымско-приморский пояс</strong> - рекордная выгода ЭМ при АИ-95 121-129 ₽/л; главное узкое место - лимит 1-го диапазона (150 кВт·ч/мес), требующий специального «зарядного» лимита для домохозяйств и курортных отелей.",
    1: "<strong>Кластер 1 - Малые и периферийные города вне М-4</strong> - точечное опорное покрытие (1-2 быстрые DC-станции в адм. центрах - Майкоп, Элиста) и гибридные СЭС+СНЭ станции в туристических и степных точках.",
  };

  const clusterColors = {
    3: "#059669",
    0: "#dc2626",
    2: "#165184",
    4: "#0d9488",
    1: "#64748b",
  };

  function initClusters() {
    const listEl = document.getElementById("clusterList");
    if (!listEl) return;

    // Расположение как на макете 2×3: [3, 1], [2, 4], [0, Описание]
    const raw = DATA.clusters || [];
    const order = [3, 1, 2, 4, 0];
    const clusters = order
      .map((cid) => raw.find((c) => c.cluster_id === cid))
      .filter(Boolean);

    const cardsHtml = clusters
      .map(
        (cl, idx) => `
          <div class="cluster-item ${idx === 0 ? "is-selected" : ""}" data-cid="${cl.cluster_id}" style="border-left-color:${clusterColors[cl.cluster_id] || "#165184"};">
            <div class="cluster-item__top">
              <span>Кл. ${cl.cluster_id} - ${cl.cluster_name}</span>
              <span class="pill pill--blue">n = ${cl.n_cities}</span>
            </div>
            <div class="cluster-item__meta">
              <span>Ср. население <strong class="mono">${fmtRu(cl.mean_pop_k, 0)} тыс.</strong></span>
              <span>Ср. ЭЗС <strong class="mono">${fmtRu(cl.mean_ezs, 2)}</strong></span>
              <span>Ср. остаток <strong class="mono">${cl.mean_residual > 0 ? "+" : ""}${fmtRu(cl.mean_residual, 2)}</strong></span>
              <span>Тариф <strong class="mono">${fmtRu(cl.mean_tariff, 2)} ₽</strong></span>
            </div>
            <div class="cluster-item__cities">Примеры - ${cl.sample_cities.join(", ")}</div>
          </div>
        `
      )
      .join("");

    const initialStrategy = clusters.length ? (clusterStrategies[clusters[0].cluster_id] || "") : "";
    listEl.innerHTML = cardsHtml + `<div class="cluster-strategy-slot" id="clusterStrategyBox"><div>${initialStrategy}</div></div>`;

    const boxEl = document.getElementById("clusterStrategyBox");
    listEl.querySelectorAll(".cluster-item").forEach((el) => {
      el.addEventListener("click", () => {
        const cid = Number(el.dataset.cid);
        listEl.querySelectorAll(".cluster-item").forEach((x) => x.classList.remove("is-selected"));
        el.classList.add("is-selected");
        if (boxEl) {
          boxEl.style.borderLeftColor = clusterColors[cid] || "#165184";
          boxEl.innerHTML = `<div>${clusterStrategies[cid] || ""}</div>`;
        }
      });
    });
  }

  // -------------------- 9. Переключатели графиков (Слайды 7 и 8) + PDF + маскот --------------------
  function bindFigTabs(tabsId, cardId, imgId, capId) {
    const tabs = document.getElementById(tabsId);
    const card = document.getElementById(cardId);
    const img = document.getElementById(imgId);
    const cap = document.getElementById(capId);
    if (!tabs || !card || !img || !cap) return;

    tabs.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        tabs.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        const fig = btn.dataset.fig;
        const caption = btn.dataset.cap;
        img.src = fig;
        img.alt = caption;
        card.dataset.figure = fig;
        card.dataset.caption = caption;
        cap.textContent = caption;
      });
    });
  }

  function initExtras() {
    const pdfLink = document.getElementById("pdfReportLink");
    if (pdfLink && (location.protocol === "file:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
      pdfLink.href = "../report.pdf";
    }

    // Ненавязчивый интерактивный талисман студии (pop-cat при клике)
    const mascotBtn = document.getElementById("mascotBtn");
    const mascotImg = document.getElementById("mascotImg");
    let popTimer = null;
    if (mascotBtn && mascotImg) {
      mascotBtn.addEventListener("click", () => {
        mascotImg.src = "assets/brand/goyda-cat-open.png";
        mascotBtn.classList.add("is-pop");
        clearTimeout(popTimer);
        popTimer = setTimeout(() => {
          mascotImg.src = "assets/brand/goyda-cat-closed.png";
          mascotBtn.classList.remove("is-pop");
        }, 380);
      });
    }
  }

  // -------------------- Старт --------------------
  buildToc();
  initTcoCalculator();
  initBenchmark();
  initH1Slide();
  initH2Table();
  initUfoTable();
  initClusters();
  initExtras();

  // Восстановление слайда из URL hash (#slide-5)
  const hashMatch = location.hash.match(/^#slide-(\d+)$/);
  const initialSlide = hashMatch ? parseInt(hashMatch[1], 10) - 1 : 0;
  goToSlide(initialSlide, false);
})();
