(function () {
  'use strict';

  /* =========================================================
   * 1. API 계층: server.py의 /api/... 호출
   *    - 상대 경로라서 Colab 프록시 같은 하위 경로에서도 동작
   * ========================================================= */
  const API_BASE = 'api';

  async function getJSON(path, params) {
    const qs = params ? '?' + new URLSearchParams(params).toString() : '';
    const res = await fetch(API_BASE + path + qs, { headers: { Accept: 'application/json' } });
    let body = null;
    try { body = await res.json(); } catch (e) { /* 본문 없음 */ }
    if (!res.ok) throw new Error((body && body.error) || ('HTTP ' + res.status));
    return body;
  }

  const api = {
    /** 원본 레시피 목록 → [{ id, name }] */
    listRecipes: function () {
      return getJSON('/recipes');
    },
    /** 원본 레시피 상세 → { id, name, ingredients, steps } */
    getRecipe: function (id) {
      return getJSON('/recipes/' + encodeURIComponent(id));
    },
    /** 뺄 재료 선택 → [{ ingredient_name, category, food_group }] */
    getSubstitutes: function (recipeId, ingredientName) {
      return getJSON('/substitutes', { recipe_id: recipeId, ingredient_name: ingredientName });
    },
    /** 대체할 재료 선택 → [{ id, name, similarity }] */
    getSubstituteRecipes: function (recipeId, ingredientName) {
      return getJSON('/substitute-recipes', { recipe_id: recipeId, ingredient_name: ingredientName });
    },
    /** 대체 레시피 상세 → { id, name, ingredients, steps, similarity } */
    getSubstituteRecipe: function (id) {
      return getJSON('/substitute-recipes/' + encodeURIComponent(id));
    }
  };

  /* =========================================================
   * 2. 상태
   * ========================================================= */
  const state = {
    booting: true,     // 첫 목록 로딩
    fatal: false,      // 첫 목록 로딩 실패
    error: '',         // 상단 오류 메시지
    pending: 0,        // 지금 불러오는 슬롯 (1·2·3, 없으면 0)
    list: [],          // 슬롯 1 목록 [{id, name}]
    orig: null,        // 슬롯 1 상세
    target: null,      // 뺄 재료
    subs: [],          // 슬롯 2 [{ingredient_name, category, food_group}]
    sub: null,         // 고른 대체 재료 이름
    results: [],       // 슬롯 3 목록 [{id, name, similarity}]
    detail: null       // 슬롯 3 상세
  };
  let reqSeq = 0; // 요청 번호 (늦게 도착한 이전 요청의 응답 무시용)

  /* =========================================================
   * 3. 표시용 도우미
   * ========================================================= */
  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function titleCase(s) {
    return String(s || '')
      .replace(/ s( |$)/g, "'s$1")
      .replace(/(^|\s)([a-z])/g, function (m, a, b) { return a + b.toUpperCase(); });
  }
  function cleanStep(s) {
    const t = String(s || '').replace(/\s+([,.;:!?])/g, '$1').trim();
    return t.charAt(0).toUpperCase() + t.slice(1);
  }
  function simText(v) {
    return typeof v === 'number' && isFinite(v) ? v.toFixed(2) : '-';
  }
  // 상세 재료 중 대체 재료에 해당하는지 판단
  //   - 소문자 단어로 나누고 끝의 s/es를 뗀 뒤, 짧은 쪽의 단어가 모두 긴 쪽에 있으면 같은 재료
  function words(s) {
    return String(s || '').toLowerCase().split(/[^a-z0-9-]+/).filter(Boolean)
      .map(function (w) { return w.replace(/(es|s)$/, ''); });
  }
  function sameIngredient(a, b) {
    const A = words(a), B = words(b);
    if (!A.length || !B.length) return false;
    const short = A.length <= B.length ? A : B, long = A.length <= B.length ? B : A;
    return short.every(function (w) { return long.indexOf(w) !== -1; });
  }

  const ICON_CHEV = '<svg class="card__chev" aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#8C7B6D" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>';
  const ICON_BACK = '<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 6l-6 6 6 6"/></svg>';
  const ICON_ARROW = '<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8C7B6D" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>';
  const LOADING = '<p class="hint">불러오는 중…</p>';

  function stepsHtml(steps, green) {
    return '<ol class="steps' + (green ? ' steps--green' : '') + '">' +
      (steps || []).map(function (t, i) {
        return '<li><span class="steps__num" aria-hidden="true">' + (i + 1) + '</span>' +
          '<span class="steps__text">' + esc(cleanStep(t)) + '</span></li>';
      }).join('') + '</ol>';
  }

  /* =========================================================
   * 4. 렌더링
   * ========================================================= */
  function renderSlot1() {
    if (state.pending === 1) return LOADING;
    if (!state.orig) {
      return '<h2 class="title-md">레시피 목록</h2>' +
        '<p class="caption">레시피를 눌러 재료와 조리 과정을 확인하세요</p>' +
        '<div class="list">' + state.list.map(function (r, i) {
          return '<button type="button" class="card" data-action="open-orig" data-i="' + i + '">' +
            '<span class="card__row"><span class="card__name">' + esc(titleCase(r.name)) + '</span>' + ICON_CHEV + '</span></button>';
        }).join('') + '</div>';
    }
    const r = state.orig;
    return '<button type="button" class="back" data-action="back-orig">' + ICON_BACK + '목록으로</button>' +
      '<p class="eyebrow">원본 레시피</p>' +
      '<h2 class="title-lg">' + esc(titleCase(r.name)) + '</h2>' +
      '<div class="section-head"><h3 class="section-title">재료</h3><span class="caption" style="margin:0">뺄 재료를 눌러보세요</span></div>' +
      '<div class="chips">' + (r.ingredients || []).map(function (n, i) {
        return '<button type="button" class="chip-btn" data-action="pick-ing" data-i="' + i + '" aria-pressed="' + (n === state.target) + '">' + esc(n) + '</button>';
      }).join('') + '</div>' +
      '<h3 class="section-title section-title--steps">조리 과정</h3>' +
      stepsHtml(r.steps, false);
  }

  function renderSlot2() {
    if (!state.target) {
      return '<p class="hint">왼쪽에서 레시피를 열고 뺄 재료를 누르면 여기에 대체 재료 후보가 나와요.</p>';
    }
    let html = '<h2 class="ask"><span class="pill pill--out">' + esc(state.target) + '</span>무엇으로 대체하시겠어요?</h2>';
    if (state.pending === 2) return html + '<div style="margin-top:14px">' + LOADING + '</div>';
    if (!state.subs.length) {
      return html + '<p class="hint" style="margin-top:14px">이 재료는 아직 대체 후보가 없어요. 다른 재료를 골라보세요.</p>';
    }
    html += '<p class="caption" style="margin:10px 0 14px">대체 재료 후보 ' + state.subs.length + '개</p>';
    html += '<div class="sub-list">' + state.subs.map(function (c, i) {
      const info = [c.category, c.food_group].filter(Boolean).join(' · ');
      return '<button type="button" class="sub-btn" data-action="pick-sub" data-i="' + i + '" aria-pressed="' + (c.ingredient_name === state.sub) + '">' +
        '<span class="sub-btn__text"><span class="sub-btn__name">' + esc(c.ingredient_name) + '</span>' +
        (info ? '<span class="sub-btn__info">' + esc(info) + '</span>' : '') + '</span></button>';
    }).join('') + '</div>';
    return html;
  }

  function renderSlot3() {
    if (!state.sub) return ''; // 대체 재료 선택 전에는 비워 둠
    if (state.pending === 3) return LOADING;

    if (!state.detail) {
      return '<h2 class="title-md">' + esc(state.sub) + '(으)로 바꾼 유사 레시피</h2>' +
        '<p class="caption">레시피 ' + state.results.length + '개 · 유사도 높은 순</p>' +
        '<div class="list">' + state.results.map(function (r, i) {
          return '<button type="button" class="card" data-action="open-result" data-i="' + i + '">' +
            '<span class="card__row"><span class="card__name">' + esc(titleCase(r.name)) + '</span>' + ICON_CHEV + '</span>' +
            '<span class="card__meta"><span>유사도 ' + simText(r.similarity) + '</span></span></button>';
        }).join('') + '</div>';
    }

    const r = state.detail;
    return '<button type="button" class="back" data-action="back-result">' + ICON_BACK + '목록으로</button>' +
      '<p class="eyebrow eyebrow--green">대체 레시피</p>' +
      '<h2 class="title-lg">' + esc(titleCase(r.name)) + '</h2>' +
      '<p class="detail-meta"><span class="pill pill--neutral">유사도 ' + simText(r.similarity) + '</span></p>' +
      '<div class="swap"><span class="pill pill--out">' + esc(state.target) + '</span>' + ICON_ARROW +
      '<span class="pill pill--in">' + esc(state.sub) + '</span></div>' +
      '<h3 class="section-title" style="margin:24px 0 10px">재료</h3>' +
      '<ul class="chips">' + (r.ingredients || []).map(function (n) {
        return '<li class="chip' + (sameIngredient(n, state.sub) ? ' chip--sub' : '') + '">' + esc(n) + '</li>';
      }).join('') + '</ul>' +
      '<h3 class="section-title section-title--steps">조리 과정</h3>' +
      stepsHtml(r.steps, true);
  }

  const el = {
    status: document.getElementById('status'),
    s1: document.getElementById('slot1'),
    s2: document.getElementById('slot2'),
    s3: document.getElementById('slot3')
  };

  function render() {
    const msg = state.booting ? '레시피 목록을 불러오는 중…' : state.error;
    el.status.hidden = !msg;
    el.status.className = 'status' + (state.error ? ' status--error' : '');
    el.status.textContent = msg || '';
    const blank = state.booting || state.fatal;
    el.s1.innerHTML = blank ? '' : renderSlot1();
    el.s2.innerHTML = blank ? '' : renderSlot2();
    el.s3.innerHTML = blank ? '' : renderSlot3();
  }

  /* =========================================================
   * 5. 동작
   * ========================================================= */
  function resetFrom(level) {
    // level부터 뒤쪽 상태 초기화
    //   - 'orig' → 슬롯 1 상세부터 전부
    //   - 'target' → 슬롯 2부터
    //   - 'sub' → 슬롯 3만
    if (level === 'orig') state.orig = null;
    if (level === 'orig' || level === 'target') { state.target = null; state.subs = []; }
    state.sub = null; state.results = []; state.detail = null;
  }

  // 요청 하나를 보내고 결과를 화면에 반영
  //   - slot: 불러오는 동안 "불러오는 중…"을 띄울 슬롯
  //   - before: 요청 전에 바꿀 상태, load: 요청, apply: 응답 반영
  //   - 그 사이 새 요청이 시작됐으면 응답을 버림
  async function run(slot, before, load, apply) {
    const my = ++reqSeq;
    state.error = '';
    if (before) before();
    state.pending = slot;
    render();
    try {
      const data = await load();
      if (my !== reqSeq) return;
      apply(data);
    } catch (e) {
      if (my !== reqSeq) return;
      console.error(e);
      state.error = '불러오지 못했어요: ' + e.message;
    }
    state.pending = 0;
    render();
  }

  const actions = {
    'open-orig': function (btn) {
      const item = state.list[Number(btn.dataset.i)];
      run(1, function () { resetFrom('orig'); },
        function () { return api.getRecipe(item.id); },
        function (r) { state.orig = r; });
    },
    'back-orig': function () { ++reqSeq; state.pending = 0; state.error = ''; resetFrom('orig'); render(); },
    'pick-ing': function (btn) {
      const ing = state.orig.ingredients[Number(btn.dataset.i)];
      if (ing === state.target) { ++reqSeq; state.pending = 0; resetFrom('target'); render(); return; }
      run(2, function () { resetFrom('target'); state.target = ing; },
        function () { return api.getSubstitutes(state.orig.id, ing); },
        function (subs) { state.subs = subs || []; });
    },
    'pick-sub': function (btn) {
      const sub = state.subs[Number(btn.dataset.i)].ingredient_name;
      run(3, function () { resetFrom('sub'); state.sub = sub; },
        function () { return api.getSubstituteRecipes(state.orig.id, sub); },
        function (results) { state.results = results || []; });
    },
    'open-result': function (btn) {
      const item = state.results[Number(btn.dataset.i)];
      run(3, null,
        function () { return api.getSubstituteRecipe(item.id); },
        function (r) {
          if (r && r.similarity == null) r.similarity = item.similarity; // 상세에 유사도가 없으면 목록 값 사용
          state.detail = r; el.s3.scrollTop = 0;
        });
    },
    'back-result': function () { ++reqSeq; state.pending = 0; state.error = ''; state.detail = null; render(); }
  };

  document.querySelector('.slots').addEventListener('click', function (e) {
    const btn = e.target.closest('[data-action]');
    if (btn && actions[btn.dataset.action]) actions[btn.dataset.action](btn);
  });

  /* =========================================================
   * 6. 시작
   * ========================================================= */
  render();
  api.listRecipes()
    .then(function (list) { state.list = list || []; })
    .catch(function (e) {
      console.error(e);
      state.fatal = true;
      state.error = '레시피 목록을 불러오지 못했어요. server.py가 실행 중인지 확인해 주세요. (' + e.message + ')';
    })
    .then(function () { state.booting = false; render(); });
})();
