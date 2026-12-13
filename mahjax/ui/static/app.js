// Play and replay share one board. The server sends a list of positions and the
// browser plays through them, so nothing here decides what is legal -- it only
// draws what arrived and sends back the action the player picked.

const $ = (id) => document.getElementById(id);
const el = {
  stage: $("stage"),
  table: $("table"),
  seats: $("seats"),
  center: $("center"),
  actions: $("actions"),
  start: $("start"),
  startNote: $("startNote"),
  playTools: $("playTools"),
  status: $("status"),
  drawer: $("drawer"),
  scrim: $("scrim"),
  overlay: $("overlay"),
  resultTitle: $("resultTitle"),
  resultBody: $("resultBody"),
  resultNext: $("resultNext"),
  resultPanel: $("resultPanel"),
  finalPanel: $("finalPanel"),
  finalBody: $("finalBody"),
  replayBar: $("replayBar"),
  replayLabel: $("replayLabel"),
  replayTools: $("replayTools"),
  viewpoint: $("viewpoint"),
  showAll: $("showAll"),
  recordList: $("recordList"),
};

const HONOURS = ["east", "south", "west", "north", "white", "gd", "rd"];
const NORTH = 30; // the tile a kita sets aside
const ACTION_ORDER = ["ron", "tsumo", "kan", "pon", "chi", "riichi", "kita", "kyuushu"];

/** The words this script writes, in each language of the 言語 menu. The
 *  page's fixed words are in index.html, with the other languages in data-en,
 *  data-ko and data-zh. */
const TEXT = {
  ja: {
    winds: ["東", "南", "西", "北"],
    windMarks: ["東", "南", "西", "北"],
    honours: ["東", "南", "西", "北", "白", "發", "中"],
    tileGap: "",
    redFive: (tile) => `赤${tile}`,
    action: { ron: "ロン", tsumo: "ツモ", kan: "カン", pon: "ポン", chi: "チー", riichi: "リーチ", kyuushu: "九種九牌", kita: "北抜き", pass: "パス" },
    resultTitle: { tsumo: "ツモ", ron: "ロン", draw: "流局", abortive: "途中流局" },
    abortive: { kyuushu: "九種九牌", four_winds: "四風連打", four_riichi: "四家立直", four_kans: "四槓散了", triple_ron: "三家和" },
    event: {
      discard: "打", riichi: "立直", tsumo: "ツモ", ron: "ロン", pass: "パス", dummy: "", kyuushu: "九種九牌",
      pon: "ポン", chi: "チー", kan_open: "明槓", kan_added: "加槓", kan_closed: "暗槓", kita: "北抜き",
    },
    round: (wind, n) => `${wind}${n}局`,
    honba: (n) => ` ${n}本場`,
    sticks: (honba, kyotaku) => `${honba}本場　供託 ${kyotaku}`,
    remaining: (n) => `残り ${n}`,
    deal: "配牌",
    sep: " ・ ",
    gameOver: "終局",
    claim: "鳴きますか",
    yourTurn: "あなたの番",
    toFinal: "終局へ",
    nextRound: "次の局へ",
    score: "点数",
    change: "増減",
    rank: "順位",
    uma: "順位点",
    rankOf: (n) => `${n}位`,
    winLine: (who, from, points) => `${who} ・ ${from === null ? "ツモ" : `${from} から`} ・ ${points}点`,
    nagashi: (who) => `流し満貫 ${who}`,
    tenpai: "聴牌",
    noten: "不聴",
    doraMarker: "ドラ",
    uraMarker: "裏",
    doraHan: "ドラ",
    akaHan: "赤ドラ",
    uraHan: "裏ドラ",
    kitaHan: "抜きドラ",
    han: (n) => `${n}翻`,
    total: (han, fu) => `${han}翻 ${fu}符`,
    yakuman: (n) => `役満 ${n}倍`,
    notSaved: "この対局は保存されていません",
    play: "再生",
    stop: "停止",
    noRecords: "保存された牌譜はありません。",
    modes: { half: "半荘", east: "東風", single: "一局" },
    redRule: (red) => (red ? "赤あり" : "赤なし"),
    threePlayer: "三人麻雀",
    transparent: "透明牌麻雀",
    riverTiles: (n) => `河 ${n}/70`,
    unfinished: "中断",
    newGame: "新規対局",
    backToGame: "対局に戻る",
    confirmEnd: "対局を終了しますか？",
    starting: "準備中…",
    loading: "牌譜を読み込み中…",
    cannotOpen: (message) => `このページを開けません: ${message}`,
  },
  en: {
    winds: ["East", "South", "West", "North"],
    windMarks: ["E", "S", "W", "N"],
    honours: ["East", "South", "West", "North", "White", "Green", "Red"],
    tileGap: " ",
    redFive: (tile) => `red ${tile}`,
    action: { ron: "Ron", tsumo: "Tsumo", kan: "Kan", pon: "Pon", chi: "Chi", riichi: "Riichi", kyuushu: "Nine Terminals", kita: "Kita", pass: "Pass" },
    resultTitle: { tsumo: "Tsumo", ron: "Ron", draw: "Exhaustive Draw", abortive: "Abortive Draw" },
    abortive: { kyuushu: "Nine Terminals", four_winds: "Four Winds", four_riichi: "Four Riichi", four_kans: "Four Kans", triple_ron: "Triple Ron" },
    event: {
      discard: "discards", riichi: "riichi", tsumo: "tsumo", ron: "ron", pass: "passes", dummy: "", kyuushu: "nine terminals",
      pon: "pon", chi: "chi", kan_open: "open kan", kan_added: "added kan", kan_closed: "closed kan", kita: "kita",
    },
    round: (wind, n) => `${wind} ${n}`,
    honba: (n) => `, honba ${n}`,
    sticks: (honba, kyotaku) => `Honba ${honba}\u2003Sticks ${kyotaku}`,
    remaining: (n) => `Wall ${n}`,
    deal: "Deal",
    sep: " · ",
    gameOver: "Game over",
    claim: "Call?",
    yourTurn: "Your turn",
    toFinal: "Final standings",
    nextRound: "Next round",
    score: "Score",
    change: "Change",
    rank: "Rank",
    uma: "Uma",
    rankOf: (n) => ["1st", "2nd", "3rd"][n - 1] || `${n}th`,
    winLine: (who, from, points) => `${who} · ${from === null ? "Tsumo" : `Ron from ${from}`} · ${points} points`,
    nagashi: (who) => `Nagashi mangan: ${who}`,
    tenpai: "Tenpai",
    noten: "Noten",
    doraMarker: "Dora",
    uraMarker: "Ura",
    doraHan: "Dora",
    akaHan: "Red Fives",
    uraHan: "Ura Dora",
    kitaHan: "Kita Dora",
    han: (n) => `${n} han`,
    total: (han, fu) => `${han} han ${fu} fu`,
    yakuman: (n) => `Yakuman ×${n}`,
    notSaved: "This game was not saved",
    play: "Play",
    stop: "Stop",
    noRecords: "No saved games.",
    modes: { half: "Half game", east: "East only", single: "One round" },
    redRule: (red) => (red ? "Red fives" : "No red fives"),
    threePlayer: "3-player",
    transparent: "Transparent mahjong",
    riverTiles: (n) => `River ${n}/70`,
    unfinished: "unfinished",
    newGame: "New game",
    backToGame: "Back to the game",
    confirmEnd: "End this game?",
    starting: "Starting…",
    loading: "Loading the record…",
    cannotOpen: (message) => `Cannot open this page: ${message}`,
  },
  // Mostly the words of the Korean translation in #86.
  ko: {
    winds: ["동", "남", "서", "북"],
    windMarks: ["동", "남", "서", "북"],
    honours: ["동", "남", "서", "북", "백", "발", "중"],
    tileGap: " ",
    redFive: (tile) => `적${tile}`,
    action: { ron: "론", tsumo: "쯔모", kan: "깡", pon: "퐁", chi: "치", riichi: "리치", kyuushu: "구종구패", kita: "북 빼기", pass: "스킵" },
    resultTitle: { tsumo: "쯔모", ron: "론", draw: "유국", abortive: "도중유국" },
    abortive: { kyuushu: "구종구패", four_winds: "사풍연타", four_riichi: "사가리치", four_kans: "사깡산료", triple_ron: "삼가화" },
    event: {
      discard: "타패", riichi: "리치", tsumo: "쯔모", ron: "론", pass: "스킵", dummy: "", kyuushu: "구종구패",
      pon: "퐁", chi: "치", kan_open: "대명깡", kan_added: "소명깡", kan_closed: "안깡", kita: "북 빼기",
    },
    round: (wind, n) => `${wind}${n}국`,
    honba: (n) => ` ${n}본장`,
    sticks: (honba, kyotaku) => `${honba}본장 공탁 ${kyotaku}`,
    remaining: (n) => `남은 패 ${n}`,
    deal: "배패",
    sep: " · ",
    gameOver: "종국",
    claim: "울기",
    yourTurn: "내 차례",
    toFinal: "최종 결과",
    nextRound: "다음 국",
    score: "점수",
    change: "증감",
    rank: "순위",
    uma: "우마",
    rankOf: (n) => `${n}위`,
    winLine: (who, from, points) => `${who} · ${from === null ? "쯔모" : `${from}에게서 론`} · ${points}점`,
    nagashi: (who) => `유국만관 ${who}`,
    tenpai: "텐파이",
    noten: "노텐",
    doraMarker: "도라",
    uraMarker: "뒷도라",
    doraHan: "도라",
    akaHan: "적도라",
    uraHan: "뒷도라",
    kitaHan: "북도라",
    han: (n) => `${n}판`,
    total: (han, fu) => `${han}판 ${fu}부`,
    yakuman: (n) => `${n}배 역만`,
    notSaved: "이 대국은 저장되지 않았습니다",
    play: "재생",
    stop: "정지",
    noRecords: "저장된 패보가 없습니다.",
    modes: { half: "반장전", east: "동풍전", single: "단판전" },
    redRule: (red) => (red ? "적도라 있음" : "적도라 없음"),
    threePlayer: "3인 마작",
    transparent: "투명패 마작",
    riverTiles: (n) => `강 ${n}/70`,
    unfinished: "중단",
    newGame: "새 대국",
    backToGame: "대국으로 돌아가기",
    confirmEnd: "대국을 종료할까요?",
    starting: "준비 중…",
    loading: "패보를 불러오는 중…",
    cannotOpen: (message) => `이 페이지를 열 수 없습니다: ${message}`,
  },
  // Simplified Chinese, mostly in the words the UI before #147 used.
  zh: {
    winds: ["东", "南", "西", "北"],
    windMarks: ["东", "南", "西", "北"],
    honours: ["东", "南", "西", "北", "白", "发", "中"],
    tileGap: "",
    redFive: (tile) => `赤${tile}`,
    action: { ron: "荣和", tsumo: "自摸", kan: "杠", pon: "碰", chi: "吃", riichi: "立直", kyuushu: "九种九牌", kita: "拔北", pass: "跳过" },
    resultTitle: { tsumo: "自摸", ron: "荣和", draw: "流局", abortive: "途中流局" },
    abortive: { kyuushu: "九种九牌", four_winds: "四风连打", four_riichi: "四家立直", four_kans: "四杠散了", triple_ron: "三家和了" },
    event: {
      discard: "打", riichi: "立直", tsumo: "自摸", ron: "荣和", pass: "跳过", dummy: "", kyuushu: "九种九牌",
      pon: "碰", chi: "吃", kan_open: "明杠", kan_added: "加杠", kan_closed: "暗杠", kita: "拔北",
    },
    round: (wind, n) => `${wind}${n}局`,
    honba: (n) => ` ${n}本场`,
    sticks: (honba, kyotaku) => `${honba}本场　立直棒 ${kyotaku}`,
    remaining: (n) => `余牌 ${n}`,
    deal: "配牌",
    sep: " · ",
    gameOver: "终局",
    claim: "要鸣牌吗？",
    yourTurn: "你的回合",
    toFinal: "最终结果",
    nextRound: "下一局",
    score: "点数",
    change: "增减",
    rank: "顺位",
    uma: "顺位点",
    rankOf: (n) => `${n}位`,
    winLine: (who, from, points) => `${who} · ${from === null ? "自摸" : `${from} 放铳`} · ${points}点`,
    nagashi: (who) => `流局满贯 ${who}`,
    tenpai: "听牌",
    noten: "未听牌",
    doraMarker: "宝牌",
    uraMarker: "里宝牌",
    doraHan: "宝牌",
    akaHan: "赤宝牌",
    uraHan: "里宝牌",
    kitaHan: "拔北宝牌",
    han: (n) => `${n}番`,
    total: (han, fu) => `${han}番 ${fu}符`,
    yakuman: (n) => `${n}倍役满`,
    notSaved: "此对局未保存",
    play: "播放",
    stop: "停止",
    noRecords: "没有已保存的牌谱。",
    modes: { half: "半庄战", east: "东风战", single: "单局战" },
    redRule: (red) => (red ? "有赤牌" : "无赤牌"),
    threePlayer: "三人麻将",
    transparent: "透明牌麻将",
    riverTiles: (n) => `河 ${n}/70`,
    unfinished: "中断",
    newGame: "新对局",
    backToGame: "返回对局",
    confirmEnd: "要结束对局吗？",
    starting: "准备中…",
    loading: "正在读取牌谱…",
    cannotOpen: (message) => `无法打开此页面：${message}`,
  },
};

/** One word or phrase in the page's language; phrases take their numbers and names. */
function say(key, ...args) {
  const entry = TEXT[S.lang][key];
  return typeof entry === "function" ? entry(...args) : entry;
}

/** A seat as the board names it: yours by your name (You unless 詳細設定 gives another),
 *  the others by their index in the env. ``seats`` are a frame's or a replay's. */
function seatLabel(seat, seats = S.current && S.current.seats) {
  const info = seats && seats[seat];
  if (info && info.kind === "human") return info.name || "You";
  return `Player ${seat}`;
}

/** A name the server sends in every language (an option's label, a yaku's
 *  name): ``label`` holds the Japanese, ``labelEn`` the English, ``labelKo``
 *  the Korean and ``labelZh`` the Chinese. */
function localized(item, key) {
  if (S.lang === "ja") return item[key];
  return item[key + S.lang[0].toUpperCase() + S.lang.slice(1)] || item[key];
}

const S = {
  mode: "idle",
  gameId: null,
  replay: null,
  frames: [],
  index: 0,
  current: null,
  queue: [],
  timer: null,
  viewpoint: 0,
  showAll: true,
  lang: "ja",
  delay: 700,
  busy: false,
  recordId: null,
  lastGameRequest: null,
  autoOn: false,
  autoTimer: null,
  // The options of the toggles beside the board, kept for the next game too.
  hideHands: true,
  noCalls: false,
  autoWin: false,
};

// ------------------------------------------------------------------- network

async function call(method, url, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch (_) {
      /* the body was not JSON; the status line will have to do */
    }
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

/** The game's requests go one at a time, in the order they were made, so that the
 *  frames of a toggle never arrive ahead of those of the move made before it. */
let inFlight = Promise.resolve();

function inTurn(request) {
  const run = inFlight.then(request, request);
  inFlight = run.catch(() => {});
  return run;
}

const api = {
  agents: (env) => call("GET", `/api/agents?env=${encodeURIComponent(env)}`),
  createGame: (body) => call("POST", "/api/games", body),
  getGame: (id) => call("GET", `/api/games/${id}`),
  act: (id, action) => inTurn(() => call("POST", `/api/games/${id}/act`, { action })),
  nextRound: (id) => inTurn(() => call("POST", `/api/games/${id}/next`, {})),
  options: (id, body) => inTurn(() => call("PATCH", `/api/games/${id}`, body)),
  endGame: (id) => call("DELETE", `/api/games/${id}`),
  records: () => call("GET", "/api/records"),
  openReplay: (recordId) => call("POST", "/api/replays", { record_id: recordId }),
  closeReplay: (id) => call("DELETE", `/api/replays/${id}`),
  frames: (id, from, to, viewpoint, showAll) =>
    call(
      "GET",
      `/api/replays/${id}/frames?from=${from}&to=${to}` +
        (viewpoint === null ? "" : `&viewpoint=${viewpoint}`) +
        `&showAll=${showAll ? "true" : "false"}`
    ),
};

/** A page saved with its replay (``mahjax.ui.show``, ``save_html``) talks to no
 *  server: it carries the replay, every frame and the tile art in #mahjax-data.
 *  Null on a page the server sends. */
let embedded = null;

/** The carried data is gzipped JSON in base64. Tile art becomes object URLs. */
async function unpack(text) {
  const bytes = Uint8Array.from(atob(text.trim()), (c) => c.charCodeAt(0));
  const json = await new Response(
    new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  ).text();
  const data = JSON.parse(json);
  for (const set of Object.values(data.tiles)) {
    for (const [file, svg] of Object.entries(set)) {
      set[file] = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
    }
  }
  return data;
}

/** The frames the server would send: with ``showAll`` off, only the viewpoint's
 *  hand, until a round result turns every hand over. */
function embeddedFrames(from, to) {
  return embedded.frames.slice(from, to).map((frame) => {
    if (S.showAll || frame.result) return frame;
    const seats = frame.seats.map((seat, i) => (i === S.viewpoint ? seat : hideHand(seat)));
    return { ...frame, seats };
  });
}

/** A revealed seat as the others see it: no hand. On the transparent table the glass tiles stay in
 *  view, as the server sends a hidden hand there (``glassTiles``, ``drawnShown``, ``drawnHidden``). */
function hideHand(seat) {
  if (!seat.hand || !seat.handGlass) return { ...seat, hand: null, drawn: null };
  const shown = seat.hand.filter((_, i) => seat.handGlass[i]);
  const hasDrawn = seat.drawn !== null && seat.drawn !== undefined;
  if (hasDrawn && seat.drawnGlass) shown.splice(shown.lastIndexOf(seat.drawn), 1);
  return {
    ...seat,
    hand: null,
    handGlass: null,
    drawn: null,
    drawnGlass: null,
    glassTiles: shown,
    drawnShown: hasDrawn && seat.drawnGlass ? seat.drawn : null,
    drawnHidden: hasDrawn && !seat.drawnGlass,
  };
}

/** The class of a tile on the transparent table: "glass" for a glass copy. ``glass`` is
 *  true / false there and null / undefined on the other tables, which have no glass. */
function glassClass(glass, cls) {
  const parts = [cls, glass === true ? "glass" : null].filter(Boolean);
  return parts.length ? parts.join(" ") : undefined;
}

// -------------------------------------------------------------------- pieces

function div(cls, text) {
  const node = document.createElement("div");
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function tileFile(tile) {
  if (tile === 34) return "5mr.svg";
  if (tile === 35) return "5pr.svg";
  if (tile === 36) return "5sr.svg";
  if (tile < 9) return `${tile + 1}m.svg`;
  if (tile < 18) return `${tile - 8}p.svg`;
  if (tile < 27) return `${tile - 17}s.svg`;
  return `${HONOURS[tile - 27]}.svg`;
}

function tileImg(tile, cls) {
  const img = document.createElement("img");
  img.className = cls ? `tile ${cls}` : "tile";
  const file = tile === null || tile === undefined ? "back.svg" : tileFile(tile);
  // Only English has tiles of its own: Korean and Chinese tiles carry the same characters as Japanese ones.
  const set = S.lang === "en" ? "en" : "ja";
  img.src = embedded ? embedded.tiles[set][file] : `/tiles/${set}/${file}`;
  img.alt = "";
  img.draggable = false;
  return img;
}

function sideways(tile, cls) {
  const slot = div("sideways");
  slot.append(tileImg(tile, cls));
  return slot;
}

function roundLabel(round, seats) {
  // A wind lasts one round per seat.
  const winds = say("winds");
  return say("round", winds[Math.floor(round.index / seats)] || winds[0], (round.index % seats) + 1);
}

// ------------------------------------------------------------------ the board

/** Where seat ``abs`` sits as seen from seat ``vp``: 0 at the bottom, then 1 on
 *  the right, 2 across and 3 on the left. At three players the seat across is
 *  left empty, as it is at a three-player table. */
function seatPos(abs, vp, seats) {
  const rel = (abs - vp + seats) % seats;
  return seats === 3 && rel === 2 ? 3 : rel;
}

function viewpointSeat(v) {
  if (S.mode === "replay") return S.viewpoint;
  const human = v.seats.findIndex((s) => s.kind === "human");
  return human < 0 ? 0 : human;
}

/** Between the board and the panel beside or below it. */
const PANEL_GAP = 12;

/** What sits off the board: the toggles in a game. */
function sidePanel() {
  return el.playTools.hidden ? null : el.playTools;
}

/** Size the board to the stage. A side panel goes where it costs the board the least: in
 *  a column beside it on a wide screen, in a row below it on a tall one. The board stays
 *  centred where the room around it allows, and otherwise moves over just enough. */
function fit() {
  // The stage's padding (8px a side) is the board's margin.
  const box = el.stage.getBoundingClientRect();
  const width = box.width - 16;
  const height = box.height - 16;
  const panel = sidePanel();
  let side = Math.min(width, height);
  let shiftX = 0;
  let shiftY = 0;
  if (panel) {
    // Measured as the stylesheet lays it out, before placePanel() sizes it to the board.
    panel.style.width = "";
    panel.style.maxHeight = "";
    panel.dataset.layout = "row";
    const row = panel.getBoundingClientRect();
    panel.dataset.layout = "column";
    const column = panel.getBoundingClientRect();
    const beside = Math.min(height, width - column.width - PANEL_GAP);
    const below = Math.min(width, height - row.height - PANEL_GAP);
    if (beside >= below) {
      side = beside;
      shiftX = -Math.max(0, column.width + PANEL_GAP - (width - side) / 2);
    } else {
      panel.dataset.layout = "row";
      side = below;
      shiftY = -Math.max(0, row.height + PANEL_GAP - (height - side) / 2);
    }
  }
  side = Math.max(260, Math.floor(side));
  // A board this small has no room for some labels.
  el.table.classList.toggle("compact", side < 520);
  el.table.style.setProperty("--t", `${side}px`);
  el.table.style.setProperty("--u", `${side / 100}px`);
  el.table.style.left = `${shiftX}px`;
  el.table.style.top = `${shiftY}px`;
  if (panel) placePanel(panel);
}

/** The toggles sit level with your hand, or centred below the board. */
function placePanel(panel) {
  const stage = el.stage.getBoundingClientRect();
  const table = el.table.getBoundingClientRect();
  const column = panel.dataset.layout === "column";
  const box = panel.getBoundingClientRect();
  let left;
  let top;
  if (column) {
    left = table.right + PANEL_GAP;
    top = table.bottom - box.height;
  } else {
    left = table.left + (table.width - box.width) / 2;
    top = table.bottom + PANEL_GAP;
  }
  panel.style.left = `${Math.round(left - stage.left)}px`;
  panel.style.top = `${Math.round(top - stage.top)}px`;
}

function render(v, opts = {}) {
  S.current = v;
  el.table.hidden = false;
  el.start.hidden = true;
  el.playTools.hidden = S.mode !== "play";
  $("endBtn").hidden = S.mode !== "play";
  fit();
  const vp = viewpointSeat(v);
  renderSeats(v, vp);
  renderCenter(v, vp);
  renderActions(v);
  renderStatus(v);
  if (!v.result) clearCallouts();
  if (opts.overlay === false) el.overlay.hidden = true;
  else renderResult(v);
  if (S.mode === "replay") renderReplayBar(v);
}

/** A win is announced beside the player who made it, the way it is called out
 *  at a table, before any hand is turned over. */
function showCallouts(v, calls) {
  clearCallouts();
  const vp = viewpointSeat(v);
  for (const call of calls) {
    const node = div("callout", call.text);
    node.dataset.rel =
      call.seat === null || call.seat === undefined
        ? "center"
        : String(seatPos(call.seat, vp, v.seats.length));
    el.table.append(node);
  }
}

function clearCallouts() {
  for (const node of Array.from(el.table.querySelectorAll(".callout"))) node.remove();
}

function renderSeats(v, vp) {
  el.seats.textContent = "";
  const seats = v.seats.length;
  v.seats.forEach((seat, abs) => {
    const pos = seatPos(abs, vp, seats);
    const layer = div(pos === 0 ? "seat" : "seat other");
    layer.style.transform = `rotate(${-90 * pos}deg)`;
    const metrics = handMetrics(seat, pos === 0, seats);
    layer.append(
      riverEl(v, seat, abs),
      nameplateEl(abs, metrics),
      handEl(v, seat, abs, pos === 0, metrics)
    );
    const melds = meldsEl(seat, abs, metrics, seats);
    if (melds) layer.append(melds);
    el.seats.append(layer);
  });
}

/** Sits just above the left end of the hand, so it follows the hand's width
 *  instead of drifting off to the corner of the table. */
function nameplateEl(abs, metrics) {
  const box = div("nameplate");
  box.style.left = `${metrics.left}%`;
  box.append(div("pname", seatLabel(abs)));
  return box;
}

function riverEl(v, seat, abs) {
  const box = div("river");
  seat.river.forEach((d, i) => {
    const classes = ["cell"];
    if (d.tsumogiri) classes.push("tsumogiri");
    if (d.called) classes.push("taken");
    if (d.riichi) classes.push("declared");
    if (v.lastDiscard && v.lastDiscard.seat === abs && v.lastDiscard.index === i) {
      classes.push("last");
    }
    const cell = div(classes.join(" "));
    // The transparent table: ``opaque`` is set on every river tile, and the glass ones look like glass.
    const cls = glassClass(d.opaque === undefined ? null : !d.opaque);
    cell.append(d.riichi ? sideways(d.tile, cls) : tileImg(d.tile, cls));
    box.append(cell);
  });
  return box;
}

/** Lay a meld out the way it is set down: the called tile turned sideways, and
 *  placed on the side of the player it was taken from.
 *
 *  Returns one entry per *slot*, which is not the same as per tile: an added kan
 *  puts its fourth tile on top of the one already lying sideways, so three slots
 *  hold four tiles. */
function meldTiles(meld, ownerSeat, seats) {
  // The transparent table: ``meld.opaque`` says which tiles are the opaque copy; the others are glass.
  const glassAt = (i) => (meld.opaque ? !meld.opaque[i] : null);
  const tiles = meld.tiles.map((t, i) => ({
    tile: t, turned: false, hidden: false, stacked: false, glass: glassAt(i),
  }));
  if (meld.kind === "kan_closed") {
    if (meld.opaque) {
      // A glass tile shows its face even turned down: only the opaque one is hidden.
      tiles.forEach((piece) => { piece.hidden = !piece.glass; });
      return tiles;
    }
    tiles[0].hidden = true;
    tiles[tiles.length - 1].hidden = true;
    return tiles;
  }
  if (meld.called === null || meld.called === undefined) return tiles;

  const rel = meld.from === null ? 2 : seatPos(meld.from, ownerSeat, seats);
  const position = rel === 3 ? 0 : rel === 2 ? 1 : 2;

  if (meld.kind === "kan_added") {
    // The pon stays as it was and the added tile rides on its sideways tile.
    const slots = [tiles[0], tiles[1]];
    slots.splice(Math.min(position, slots.length), 0, {
      tile: meld.tiles[2],
      second: meld.tiles[3],
      turned: false,
      hidden: false,
      stacked: true,
      glass: glassAt(2),
      secondGlass: glassAt(3),
    });
    return slots;
  }

  const called = tiles[meld.called];
  called.turned = true;
  if (meld.kind === "chi") {
    return [called, ...tiles.filter((_, i) => i !== meld.called)];
  }
  const rest = tiles.filter((_, i) => i !== meld.called);
  rest.splice(Math.min(position, rest.length), 0, called);
  return rest;
}

/** Melds are laid down at the edge of your side of the table: the first one
 *  called ends up furthest out, later ones stack back towards the hand. The
 *  norths set aside lie further out still. */
function meldsEl(seat, ownerSeat, metrics, seats) {
  if (!seat.melds.length && !seat.kita) return null;
  const box = div("melds");
  box.style.setProperty("--meld-scale", metrics.meldScale);
  for (const meld of [...seat.melds].reverse()) box.append(meldEl(meld, ownerSeat, seats));
  if (seat.kita) {
    const norths = div("meld");
    for (let i = 0; i < seat.kita; i += 1) norths.append(tileImg(NORTH));
    box.append(norths);
  }
  return box;
}

function meldEl(meld, ownerSeat, seats) {
  const box = div("meld");
  for (const piece of meldTiles(meld, ownerSeat, seats)) {
    if (piece.stacked) {
      const slot = div("stacked");
      slot.append(tileImg(piece.second, glassClass(piece.secondGlass)), tileImg(piece.tile, glassClass(piece.glass)));
      box.append(slot);
      continue;
    }
    const tile = piece.hidden ? null : piece.tile;
    const cls = piece.hidden ? undefined : glassClass(piece.glass);
    box.append(piece.turned ? sideways(tile, cls) : tileImg(tile, cls));
  }
  return box;
}

function handEl(v, seat, abs, isSelf, metrics) {
  const anchor = div("hand-anchor");
  const row = div("hand-row");
  const canAct = isSelf && S.mode === "play" && v.prompt && !S.busy;
  const discardable = new Set(v.prompt ? v.prompt.discardable : []);
  const tsumogiri = v.prompt ? v.prompt.tsumogiri : null;

  // Each concealed tile with its kind: on the transparent table ``handGlass`` says which are glass,
  // and the drawn tile is the copy of the kind ``drawnGlass`` names. Elsewhere glass is null.
  const glassOf = (i) => (seat.handGlass ? seat.handGlass[i] : null);
  const concealed = seat.hand ? seat.hand.map((tile, i) => ({ tile, glass: glassOf(i) })) : null;
  let drawn = null;
  if (concealed && seat.drawn !== null && seat.drawn !== undefined) {
    const kind = seat.handGlass ? seat.drawnGlass : null;
    let at = -1;
    concealed.forEach((piece, i) => {
      if (piece.tile === seat.drawn && (kind === null || piece.glass === kind)) at = i;
    });
    if (at >= 0) drawn = concealed.splice(at, 1)[0];
  }
  // The transparent table: the discard of a tile's opaque copy is its own action, ``opaqueBase`` + the tile.
  const discardAction = (piece) =>
    piece.glass === false && v.opaqueBase !== null && v.opaqueBase !== undefined
      ? v.opaqueBase + piece.tile
      : piece.tile;

  const attach = (img, action) => {
    if (!canAct) return img;
    if (action === null) {
      img.classList.add("muted");
      return img;
    }
    img.classList.add("playable");
    img.addEventListener("click", () => sendAction(action, img));
    return img;
  };

  if (concealed) {
    for (const piece of concealed) {
      const action = discardAction(piece);
      row.append(attach(tileImg(piece.tile, glassClass(piece.glass)), discardable.has(action) ? action : null));
    }
    if (drawn !== null) {
      const action = discardAction(drawn);
      const play = tsumogiri !== null ? tsumogiri : discardable.has(action) ? action : null;
      row.append(attach(tileImg(drawn.tile, glassClass(drawn.glass, "drawn")), play));
    }
  } else if (seat.glassTiles) {
    // The transparent table: the glass tiles of a hidden hand are in view; only the opaque ones are backs.
    const hasDrawn = (seat.drawnShown !== null && seat.drawnShown !== undefined) || seat.drawnHidden === true;
    for (const tile of seat.glassTiles) row.append(tileImg(tile, "glass"));
    const backs = seat.handCount - seat.glassTiles.length - (hasDrawn ? 1 : 0);
    for (let i = 0; i < backs; i += 1) row.append(tileImg(null));
    if (hasDrawn) {
      const shown = seat.drawnShown !== null && seat.drawnShown !== undefined;
      row.append(shown ? tileImg(seat.drawnShown, "drawn glass") : tileImg(null, "drawn"));
    }
  } else {
    // A hidden hand still has to show that its owner is holding a fresh tile.
    const total = seat.handCount;
    const separate = abs === v.current && total % 3 === 2;
    const backs = separate ? total - 1 : total;
    for (let i = 0; i < backs; i += 1) row.append(tileImg(null));
    if (separate) row.append(tileImg(null, "drawn"));
  }
  anchor.append(row);

  anchor.style.setProperty("--hand-scale", metrics.scale);
  anchor.style.right = `${metrics.right}%`;
  return anchor;
}

/** Where the hand and the melds sit on one side of the table.
 *
 *  The melds are pinned to the edge, and the hand is centred in whatever room
 *  is left of them. Space for the drawn tile is reserved whether or not one is
 *  held, so picking a tile up never nudges the tiles you were about to click.
 */
function handMetrics(seat, isSelf, seats) {
  const ratio = 29 / 41.5;
  const tileW = (isSelf ? 7.2 : 5.6) * ratio;
  const meldTileW = 5.2 * ratio;
  const hasDrawn =
    Boolean(seat.hand) && seat.drawn !== null && seat.drawn !== undefined
      ? seat.hand.lastIndexOf(seat.drawn) >= 0
      : false;
  const concealed = (seat.hand ? seat.hand.length : seat.handCount) - (hasDrawn ? 1 : 0);

  const kita = seat.kita || 0;
  const groups = seat.melds.length + (kita ? 1 : 0);
  let meldWidth = 0;
  if (groups) {
    meldWidth = (groups - 1) * 1.1 + kita * meldTileW;
    for (const meld of seat.melds) {
      for (const piece of meldTiles(meld, 0, seats)) {
        meldWidth += piece.turned || piece.stacked ? 5.2 : meldTileW;
      }
    }
  }
  const meldScale = Math.min(1, 56 / Math.max(meldWidth, 1));
  const meldSpan = groups ? meldWidth * meldScale + 5 : 0;

  const room = 100 - meldSpan;
  const width = concealed * tileW;
  const reserved = width + 1.7 + tileW; // the drawn tile hangs off the right
  const scale = Math.min(1, (room - 3) / Math.max(reserved, 1));
  return {
    scale,
    meldScale,
    right: meldSpan,
    left: (room - reserved * scale) / 2,
    // The right end of the concealed tiles, just short of the drawn tile. That
    // row is what gets centred; the drawn tile's slot hangs off its end.
    edge: room / 2 + (width / 2) * scale,
  };
}

function renderCenter(v, vp) {
  el.center.textContent = "";
  const info = div("info");
  info.append(div("round", roundLabel(v.round, v.seats.length)));
  info.append(div("sticks", say("sticks", v.round.honba, v.round.kyotaku)));
  info.append(div("sticks", say("remaining", v.round.remaining)));
  // The transparent table: the round ends when the rivers hold 70 tiles.
  if (v.round.riverTiles !== undefined) info.append(div("sticks", say("riverTiles", v.round.riverTiles)));

  const dora = div("dora");
  v.round.dora.forEach((marker, k) => {
    // The transparent table: each indicator, drawn from the hole, is glass or opaque.
    const glass = v.round.doraGlass && marker !== null ? v.round.doraGlass[k] : null;
    dora.append(tileImg(marker, glassClass(glass)));
  });
  info.append(dora);
  el.center.append(info);

  v.seats.forEach((seat, abs) => {
    const layer = div("plate-layer");
    layer.style.transform = `rotate(${-90 * seatPos(abs, vp, v.seats.length)}deg)`;
    const windBadge = div(
      abs === v.dealer ? "seat-wind dealer" : "seat-wind",
      say("windMarks")[seat.wind]
    );
    if (abs === v.current) windBadge.classList.add("turn");
    layer.append(windBadge);
    const plate = div("plate");
    // Points are written as a table writes them, 25000, with no separator; the results too.
    plate.append(div("score", String(seat.score)));
    if (seat.riichi !== "none") plate.append(div("stick"));
    layer.append(plate);
    el.center.append(layer);
  });
}

// ------------------------------------------------------------------- actions

function renderActions(v) {
  el.actions.textContent = "";
  if (S.mode !== "play" || !v.prompt || S.busy) return;
  placeActions(v);
  const options = v.prompt.options;
  const byKind = new Map();
  for (const option of options) {
    if (!byKind.has(option.kind)) byKind.set(option.kind, []);
    byKind.get(option.kind).push(option);
  }
  for (const kind of ACTION_ORDER) {
    const list = byKind.get(kind);
    if (!list) continue;
    el.actions.append(
      list.length === 1 ? simpleButton(kind, list[0]) : choiceButton(kind, list)
    );
  }
  const pass = byKind.get("pass");
  if (pass) el.actions.append(simpleButton("pass", pass[0]));
}

/** In a row just above your hand, flush with the end of the concealed tiles
 *  rather than the drawn one, so the buttons stay put between a draw and a
 *  call. [パス] is added last, so it is always rightmost. */
function placeActions(v) {
  const metrics = handMetrics(v.seats[viewpointSeat(v)], true, v.seats.length);
  el.actions.style.right = `${100 - metrics.edge}%`;
  // Clear of the hand (7.2) and of a tile lifted by hover (1.4), both scaled.
  el.actions.style.bottom = `calc(var(--u) * ${1.4 + 8.6 * metrics.scale + 0.6})`;
}

function buttonFor(kind, label) {
  const button = document.createElement("button");
  button.textContent = label;
  if (kind === "ron" || kind === "tsumo") button.classList.add("win");
  if (kind === "pass") button.classList.add("pass");
  return button;
}

function simpleButton(kind, option) {
  const button = buttonFor(kind, localized(option, "label") || say("action")[kind] || kind);
  button.addEventListener("click", () => sendAction(option.action, button));
  return button;
}

/** Several ways to make the same call: the tile groups open upwards from the
 *  button, over the table, and the player picks the one they meant. */
function choiceButton(kind, list) {
  const wrap = div("choices");
  const button = buttonFor(kind, say("action")[kind] || kind);
  wrap.append(button);
  let menu = null;
  button.addEventListener("click", () => {
    if (menu) {
      menu.remove();
      menu = null;
      return;
    }
    menu = div("choice-menu");
    for (const option of list) {
      const choice = div("choice");
      choice.setAttribute("role", "button");
      choice.tabIndex = 0;
      // The transparent table: the plain and the opaque kind of a call show the same tiles; ``tilesGlass`` draws
      // the glass ones as glass, and the opaque kind carries its label too.
      (option.tiles || []).forEach((tile, i) => {
        choice.append(tileImg(tile, glassClass(option.tilesGlass ? option.tilesGlass[i] : null)));
      });
      if (option.opaque) choice.append(div("choice-label", localized(option, "label")));
      const pick = () => sendAction(option.action, choice);
      choice.addEventListener("click", pick);
      choice.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          pick();
        }
      });
      menu.append(choice);
    }
    wrap.append(menu);
  });
  return wrap;
}

function renderStatus(v) {
  if (S.mode === "replay") {
    el.status.textContent = "";
    return;
  }
  if (v.gameOver) el.status.textContent = say("gameOver");
  else if (v.result) el.status.textContent = "";
  else if (v.prompt) el.status.textContent = v.prompt.kind === "claim" ? say("claim") : say("yourTurn");
  else el.status.textContent = "";
}

// ------------------------------------------------------------------ playback

function play(frames) {
  if (!frames || !frames.length) return;
  S.queue.push(...frames);
  if (S.timer === null) pump();
}

/** Seats that have just called riichi, comparing one frame with the last.

 *  The frames a live game sends do not say which action produced them, but a
 *  declaration is visible in the board itself: the seat's riichi goes from
 *  none to declared and stays there for the rest of the hand. */
function newRiichiSeats(before, after) {
  if (!before || S.mode !== "play") return [];
  return after.seats
    .map((seat, i) => (seat.riichi !== "none" && before.seats[i].riichi === "none" ? i : -1))
    .filter((i) => i >= 0);
}

function pump() {
  const frame = S.queue.shift();
  if (!frame) {
    S.timer = null;
    return;
  }
  if (frame.result && S.mode === "play") {
    // A result is always the last frame, and it gets its own little sequence.
    S.queue.length = 0;
    S.timer = null;
    presentResult(frame);
    return;
  }
  const declared = newRiichiSeats(S.current, frame);
  render(frame);
  // Called out beside the player, like a win. The next frame's render clears
  // it, which gives it exactly one beat on screen.
  if (declared.length) {
    showCallouts(frame, declared.map((seat) => ({ seat, text: say("action").riichi })));
  }
  if (!S.queue.length) {
    S.timer = null;
    return;
  }
  S.timer = window.setTimeout(pump, S.delay);
}

function flush() {
  if (!S.queue.length) return;
  if (S.timer !== null) window.clearTimeout(S.timer);
  S.timer = null;
  const last = S.queue[S.queue.length - 1];
  S.queue.length = 0;
  render(last);
}

function wait(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

/** What gets announced before the hands turn over. A win belongs to the player
 *  who made it; an abortive draw ends the round for everyone, so it is called
 *  in the middle of the table whatever brought it about. Nine terminals still
 *  turns the declarer's hand over -- that is what names them. */
function calloutsFor(r) {
  if (r.type === "tsumo" || r.type === "ron") {
    return r.winners.map((w) => ({
      seat: w.seat,
      text: say("action")[r.type],
    }));
  }
  if (r.type === "abortive") {
    return [{ seat: null, text: say("abortive")[r.reason] || say("resultTitle").abortive }];
  }
  return [];
}

/** True when the result puts a hand on the table that was face down a moment
 *  ago. Your own hand was already there, so winning yourself reveals nothing
 *  new and needs no extra pause. */
function revealsAnotherHand(before, after) {
  if (!before) return false;
  const vp = viewpointSeat(after);
  return after.seats.some(
    (seat, i) => i !== vp && seat.hand && !(before.seats[i] && before.seats[i].hand)
  );
}

/** Long enough to read somebody else's hand before a dialog covers it. */
const LOOK_AT_HANDS = 1000;

/** Call it, turn the hands over, then offer the next round -- in that order,
 *  so the player sees what happened before a dialog covers the table. */
async function presentResult(frame) {
  const beat = Math.max(350, S.delay);
  const r = frame.result;
  const calls = calloutsFor(r);
  const reveal = revealsAnotherHand(S.current, frame);
  // A game ended (対局終了) during one of the pauses is not drawn again.
  const gameId = S.gameId;
  if (calls.length) {
    showCallouts(S.current || frame, calls);
    await wait(beat);
    if (S.gameId !== gameId) return;
  }
  render(frame, { overlay: false });
  await wait(beat + 400 + (reveal ? LOOK_AT_HANDS : 0));
  if (S.gameId !== gameId) return;
  clearCallouts();
  renderResult(frame);
}

async function sendAction(action, node) {
  if (S.busy || !S.gameId) return;
  const gameId = S.gameId;
  S.busy = true;
  if (node) node.classList.add("pending");
  el.actions.textContent = "";
  try {
    const data = await api.act(gameId, action);
    S.busy = false;
    if (S.gameId !== gameId) return; // the game was ended while the move was on its way
    if (data.recordId) S.recordId = data.recordId;
    play(data.frames);
  } catch (err) {
    S.busy = false;
    if (S.gameId !== gameId) return;
    el.status.textContent = err.message;
    if (S.current) render(S.current);
  }
}

// -------------------------------------------------------------------- result

function renderResult(v) {
  if (!v.result) {
    el.overlay.hidden = true;
    return;
  }
  el.resultPanel.hidden = false;
  el.finalPanel.hidden = true;
  const r = v.result;
  let title = say("resultTitle")[r.type] || r.type;
  if (r.type === "abortive" && r.reason) title = say("abortive")[r.reason] || title;
  if (r.gameOver) title += say("sep") + say("gameOver");
  el.resultTitle.textContent = title;

  const body = document.createElement("div");
  body.append(standingsTable(v, r));
  for (const winner of r.winners) body.append(winnerBlock(v, winner));
  // A nagashi mangan pays like a win but reads like a draw, so say so: without
  // it the player sees a big swing on a 流局 with nothing to explain it.
  if (r.type === "draw" && r.nagashiMangan) {
    const who = r.nagashiMangan
      .map((got, i) => (got ? seatLabel(i) : null))
      .filter(Boolean)
      .join(say("sep"));
    body.append(div("meta", say("nagashi", who)));
  }
  if (r.type === "draw" && r.tenpai) {
    const line = r.tenpai
      .map((t, i) => `${seatLabel(i)}: ${t ? say("tenpai") : say("noten")}`)
      .join(say("sep"));
    body.append(div("meta", line));
  }
  body.append(div("meta", say("sticks", r.round.honba, r.round.kyotaku)));
  el.resultBody.textContent = "";
  el.resultBody.append(body);

  el.resultNext.textContent = r.gameOver ? say("toFinal") : say("nextRound");
  el.overlay.hidden = false;
  fitPanel(el.resultPanel, el.resultBody);
}

/** Turn the summary down until it is all on screen at once.
 *
 *  A double ron with a long list of yaku is taller than a short window, and a
 *  scoreboard the player has to scroll is a scoreboard they will misread. The
 *  panel's own chrome keeps its size; everything inside the body is sized off
 *  --rs, so one number settles the whole block. Largest value that fits wins.
 */
const RS_FLOOR = 0.45;

function fitPanel(panel, body) {
  panel.style.setProperty("--rs", "1");
  if (body.scrollHeight <= body.clientHeight) return;
  let fits = RS_FLOOR;
  let tooBig = 1;
  for (let i = 0; i < 7; i += 1) {
    const mid = (fits + tooBig) / 2;
    panel.style.setProperty("--rs", mid.toFixed(3));
    if (body.scrollHeight <= body.clientHeight) fits = mid;
    else tooBig = mid;
  }
  panel.style.setProperty("--rs", fits.toFixed(3));
}

function standingsTable(v, r) {
  const table = document.createElement("table");
  const head = document.createElement("tr");
  for (const label of ["", say("score"), say("change")]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  table.append(head);
  const order = r.final
    ? r.final.map((entry) => entry.seat)
    : v.seats.map((_, i) => i);
  for (const seat of order) {
    const row = document.createElement("tr");
    const who = document.createElement("td");
    who.textContent = `${say("windMarks")[v.seats[seat].wind]} ${seatLabel(seat)}`;
    const score = document.createElement("td");
    score.textContent = String(r.scores[seat]);
    const delta = document.createElement("td");
    const value = r.deltas[seat];
    delta.textContent = (value > 0 ? "+" : "") + value;
    delta.className = value > 0 ? "plus" : value < 0 ? "minus" : "";
    row.append(who, score, delta);
    table.append(row);
  }
  return table;
}

function winnerBlock(v, w) {
  const box = div("winner");
  const from = w.from === null ? null : seatLabel(w.from);
  box.append(div(null, say("winLine", seatLabel(w.seat), from, w.points)));

  // The transparent table: the glass flags of the hand, the winning tile and the indicators (null elsewhere).
  const flag = (list, i) => (list ? list[i] : null);
  const tiles = div("tiles");
  w.hand.forEach((tile, i) => tiles.append(tileImg(tile, glassClass(flag(w.handGlass, i)))));
  if (w.winningTile !== null && w.winningTile !== undefined) {
    const glass = w.winningGlass === undefined ? null : w.winningGlass;
    tiles.append(tileImg(w.winningTile, glassClass(glass, "winning-tile")));
  }
  // Melds are drawn by the same code as on the table, so a concealed kan shows
  // its two face-down tiles and an added kan its stacked fourth here too.
  for (const meld of w.melds) tiles.append(meldEl(meld, w.seat, v.seats.length));
  // The indicators ride on the same row: a hand with many yaku is tall enough
  // already without giving them a line of their own.
  if (w.dora.length || w.uraDora.length) {
    const markers = div("markers");
    if (w.dora.length) {
      markers.append(div("marker-label", say("doraMarker")));
      w.dora.forEach((tile, i) => markers.append(tileImg(tile, glassClass(flag(w.doraGlass, i)))));
    }
    if (w.uraDora.length) {
      markers.append(div("marker-label", say("uraMarker")));
      w.uraDora.forEach((tile, i) => markers.append(tileImg(tile, glassClass(flag(w.uraDoraGlass, i)))));
    }
    tiles.append(markers);
  }
  box.append(tiles);

  const yaku = div("yaku");
  for (const entry of w.yaku) {
    yaku.append(div(null, localized(entry, "name")), div("han", say("han", entry.han)));
  }
  const extras = [
    [say("doraHan"), w.doraHan],
    [say("akaHan"), w.akaHan],
    [say("uraHan"), w.uraHan],
    [say("kitaHan"), w.kitaHan],
  ];
  for (const [name, han] of extras) {
    if (han) yaku.append(div(null, name), div("han", say("han", han)));
  }
  // Folding a long list in two costs half its height and no legibility.
  if (yaku.children.length > 10) yaku.classList.add("two-col");
  box.append(yaku);
  box.append(
    div("total", w.yakuman ? say("yakuman", w.yakuman) : say("total", w.han, w.fu))
  );

  return box;
}

/** The standings, once the last hand has been read. Points and rank bonus are
 *  shown side by side rather than added: that is how they are read. */
function showFinal(v) {
  const r = v.result;
  const rows = [...(r.final || [])].sort((a, b) => a.rank - b.rank);
  const hasUma = rows.some((entry) => entry.uma !== 0);

  const table = document.createElement("table");
  const head = document.createElement("tr");
  for (const label of hasUma ? [say("rank"), "", say("score"), say("uma")] : [say("rank"), "", say("score")]) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  table.append(head);
  for (const entry of rows) {
    const row = document.createElement("tr");
    const cells = [say("rankOf", entry.rank), seatLabel(entry.seat), String(entry.score)];
    if (hasUma) cells.push((entry.uma > 0 ? "+" : "") + entry.uma);
    cells.forEach((text, col) => {
      const td = document.createElement("td");
      td.textContent = text;
      if (hasUma && col === 3) {
        td.className = entry.uma > 0 ? "plus" : entry.uma < 0 ? "minus" : "";
      }
      row.append(td);
    });
    table.append(row);
  }

  el.finalBody.textContent = "";
  el.finalBody.append(table);
  const replayBtn = $("finalReplay");
  replayBtn.disabled = !S.recordId;
  replayBtn.title = S.recordId ? "" : say("notSaved");
  el.resultPanel.hidden = true;
  el.finalPanel.hidden = false;
  el.overlay.hidden = false;
  fitPanel(el.finalPanel, el.finalBody);
}

$("finalQuit").addEventListener("click", async () => {
  el.overlay.hidden = true;
  if (S.gameId) await api.endGame(S.gameId).catch(() => {});
  remember(null);
  showStart();
});

$("finalAgain").addEventListener("click", async () => {
  const body = { ...(S.lastGameRequest || {}), hide_hands: S.hideHands, no_calls: S.noCalls, auto_win: S.autoWin };
  delete body.seed; // a rematch should deal a new game, not repeat this one
  el.overlay.hidden = true;
  if (S.gameId) await api.endGame(S.gameId).catch(() => {});
  await startGame(body);
});

$("finalReplay").addEventListener("click", async () => {
  if (!S.recordId) {
    el.status.textContent = say("notSaved");
    return;
  }
  el.overlay.hidden = true;
  if (S.gameId) await api.endGame(S.gameId).catch(() => {});
  S.gameId = null;
  remember(null);
  await openReplay({ id: S.recordId });
});

el.resultNext.addEventListener("click", async () => {
  if (S.mode === "replay") {
    el.overlay.hidden = true;
    if (S.index < S.replay.total - 1) await goto(S.index + 1);
    return;
  }
  if (S.current && S.current.gameOver) {
    showFinal(S.current);
    return;
  }
  el.overlay.hidden = true;
  const gameId = S.gameId;
  try {
    const data = await api.nextRound(gameId);
    if (S.gameId !== gameId) return; // ended meanwhile
    if (data.recordId) S.recordId = data.recordId;
    play(data.frames);
  } catch (err) {
    if (S.gameId === gameId) el.status.textContent = err.message;
  }
});

// --------------------------------------------------------------------- replay

async function ensureLoaded(index) {
  if (S.frames[index]) return;
  const span = S.replay.rounds.find((r) => index >= r.start && index <= r.end) || {
    start: index,
    end: index,
  };
  const data = embedded
    ? { frames: embeddedFrames(span.start, span.end + 1) }
    : await api.frames(S.replay.replayId, span.start, span.end + 1, S.viewpoint, S.showAll);
  data.frames.forEach((frame, offset) => {
    S.frames[span.start + offset] = frame;
  });
}

async function goto(index) {
  if (!S.replay) return;
  const clamped = Math.max(0, Math.min(S.replay.total - 1, index));
  await ensureLoaded(clamped);
  S.index = clamped;
  render(S.frames[clamped]);
}

function roundOf(index) {
  return (
    S.replay.rounds.find((r) => index >= r.start && index <= r.end) || S.replay.rounds[0]
  );
}

function renderReplayBar(v) {
  const span = roundOf(S.index);
  const within = S.index - span.start + 1;
  const total = span.end - span.start + 1;
  const event = v.step && v.step.event ? describeEvent(v, v.step.event) : say("deal");
  const round = roundLabel(v.round, v.seats.length) + (v.round.honba ? say("honba", v.round.honba) : "");
  const text = `${round}  ${within}/${total}  ${event}`;
  el.replayLabel.textContent = text;
  el.replayLabel.title = text;
}

function describeEvent(v, event) {
  const who = v.seats[event.seat] ? seatLabel(event.seat) : "";
  const kind = say("event")[event.kind] ?? event.kind;
  const tiles = (event.tiles || []).length ? ` ${event.tiles.map(tileName).join(say("tileGap"))}` : "";
  return `${who} ${kind}${tiles}`.trim();
}

function tileName(tile) {
  if (tile >= 34) return say("redFive", ["5m", "5p", "5s"][tile - 34]);
  if (tile < 9) return `${tile + 1}m`;
  if (tile < 18) return `${tile - 8}p`;
  if (tile < 27) return `${tile - 17}s`;
  return say("honours")[tile - 27];
}

/** Auto-play walks the record one step at a time at the same pace a live game
 *  is drawn, and stops on a round result so the overlay can be read. */
function updateAutoButton() {
  const button = $("replayAuto");
  button.textContent = S.autoOn ? say("stop") : say("play");
  button.classList.toggle("playing", S.autoOn);
}

function stopAuto() {
  S.autoOn = false;
  if (S.autoTimer !== null) {
    window.clearTimeout(S.autoTimer);
    S.autoTimer = null;
  }
  updateAutoButton();
}

function scheduleAuto() {
  S.autoTimer = window.setTimeout(autoTick, Math.max(150, S.delay));
}

async function autoTick() {
  S.autoTimer = null;
  if (!S.autoOn || !S.replay) return;
  if (S.index >= S.replay.total - 1) {
    stopAuto();
    return;
  }
  await goto(S.index + 1);
  if (!S.autoOn) return; // stopped while the frame was loading
  const frame = S.frames[S.index];
  if (frame && frame.result) {
    stopAuto();
    return;
  }
  scheduleAuto();
}

$("replayAuto").addEventListener("click", () => {
  if (!S.replay) return;
  if (S.autoOn) {
    stopAuto();
    return;
  }
  S.autoOn = true;
  updateAutoButton();
  scheduleAuto();
});

el.replayBar.addEventListener("click", async (e) => {
  const button = e.target.closest("[data-jump]");
  if (!button || !S.replay) return;
  stopAuto(); // a jump means the viewer has taken over
  const span = roundOf(S.index);
  const at = S.replay.rounds.indexOf(span);
  switch (button.dataset.jump) {
    case "first":
      await goto(0);
      break;
    case "prev":
      await goto(S.index - 1);
      break;
    case "next":
      await goto(S.index + 1);
      break;
    case "last":
      await goto(S.replay.total - 1);
      break;
    case "prevRound":
      await goto(S.index === span.start && at > 0 ? S.replay.rounds[at - 1].start : span.start);
      break;
    case "nextRound":
      await goto(at + 1 < S.replay.rounds.length ? S.replay.rounds[at + 1].start : S.replay.total - 1);
      break;
    default:
      break;
  }
});

document.addEventListener("keydown", async (e) => {
  if (S.mode !== "replay") return;
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") stopAuto();
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  const span = roundOf(S.index);
  const at = S.replay.rounds.indexOf(span);
  if (e.key === "ArrowRight") {
    e.preventDefault();
    if (e.shiftKey) {
      await goto(at + 1 < S.replay.rounds.length ? S.replay.rounds[at + 1].start : S.replay.total - 1);
    } else {
      await goto(S.index + 1);
    }
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    if (e.shiftKey) {
      await goto(S.index === span.start && at > 0 ? S.replay.rounds[at - 1].start : span.start);
    } else {
      await goto(S.index - 1);
    }
  }
});

el.viewpoint.addEventListener("change", async () => {
  S.viewpoint = Number(el.viewpoint.value);
  S.frames = [];
  await goto(S.index);
});

el.showAll.addEventListener("change", async () => {
  S.showAll = el.showAll.value === "1";
  S.frames = [];
  await goto(S.index);
});

// --------------------------------------------------------------------- drawer

function openDrawer(open) {
  el.drawer.hidden = !open;
  el.scrim.hidden = !open;
  $("menuBtn").setAttribute("aria-expanded", String(open));
  if (open && !embedded) refreshRecords();
}

$("menuBtn").addEventListener("click", () => openDrawer(el.drawer.hidden));
el.scrim.addEventListener("click", () => openDrawer(false));

async function refreshAgents() {
  const env = $("cfgEnv").value;
  try {
    const agents = await api.agents(env);
    const select = $("cfgAgent");
    select.textContent = "";
    for (const agent of agents) {
      const option = document.createElement("option");
      option.value = agent.id;
      option.textContent = agent.name;
      option.title = agent.description || "";
      select.append(option);
    }
  } catch (err) {
    el.status.textContent = err.message;
  }
}

/** A three-player table has no north seat to sit at. */
function fitSeatChoices() {
  const three = $("cfgEnv").value.endsWith("_3p");
  const north = $("cfgSeat").querySelector('option[value="3"]');
  north.hidden = three;
  north.disabled = three;
  if (three && $("cfgSeat").value === "3") $("cfgSeat").value = "random";
}

$("cfgEnv").addEventListener("change", () => {
  fitSeatChoices();
  refreshAgents();
});
fitSeatChoices();

/** The start screen's title, in the page's language. */
function renderStartTitle() {
  $("startTitle").textContent = say("newGame");
}

/** The way out of a replay, at the top right where 対局終了 is in a game: back to the game
 *  the record was opened from, if one is still on, or to the start screen. */
function renderReplayClose() {
  $("replayClose").textContent = say(remembered() ? "backToGame" : "newGame");
}

/** The start screen's other way: the saved games, in the menu. */
$("startRecords").addEventListener("click", () => {
  openDrawer(true);
  refreshRecords();
  el.recordList.scrollIntoView({ block: "nearest" });
});

/** Back to the start screen, from a finished game or a replay. */
function showStart() {
  stopAuto();
  if (S.timer !== null) window.clearTimeout(S.timer);
  S.timer = null;
  S.queue.length = 0;
  S.mode = "idle";
  S.gameId = null;
  S.replay = null;
  S.frames = [];
  S.current = null;
  clearCallouts();
  el.table.hidden = true;
  el.overlay.hidden = true;
  el.replayBar.hidden = true;
  el.replayTools.hidden = true;
  el.playTools.hidden = true;
  $("endBtn").hidden = true;
  el.status.textContent = "";
  el.startNote.textContent = "";
  $("startBtn").disabled = false;
  el.start.hidden = false;
  refreshRecords();
}

/** The rules as the menu names them: "赤あり", or "三人麻雀 赤あり". */
function ruleName(env) {
  const id = env || "";
  if (id === "transparent_4p") return say("transparent");
  const rule = say("redRule", id.startsWith("red_"));
  return id.endsWith("_3p") ? `${say("threePlayer")} ${rule}` : rule;
}

async function refreshRecords() {
  try {
    const records = await api.records();
    el.recordList.textContent = "";
    if (!records.length) {
      el.recordList.append(div("hint", say("noRecords")));
      return;
    }
    for (const record of records) {
      const button = document.createElement("button");
      button.className = "record";
      const when = new Date(record.createdAt).toLocaleString();
      const mode = say("modes")[record.roundMode] || record.roundMode;
      const rule = ruleName(record.env);
      const unfinished = record.complete ? "" : say("sep") + say("unfinished");
      button.append(div("when", `${when}${say("sep")}${rule} ${mode}${unfinished}`));
      button.append(div("who", record.players.map((p) => p.name).join(" / ")));
      button.addEventListener("click", () => openReplay(record));
      el.recordList.append(button);
    }
  } catch (err) {
    el.recordList.textContent = err.message;
  }
}

$("refreshRecords").addEventListener("click", refreshRecords);

// ----------------------------------------------------------------- lifecycle

function collectGameRequest() {
  const seatValue = $("cfgSeat").value;
  const seed = $("cfgSeed").value;
  const mode = el.start.querySelector('input[name="cfgMode"]:checked');
  const body = {
    env_id: $("cfgEnv").value,
    round_mode: mode ? mode.value : "half",
    agent_id: $("cfgAgent").value || null,
    human_seat: seatValue === "none" ? null : seatValue === "random" ? 0 : Number(seatValue),
    random_seat: seatValue === "random",
    human_name: $("cfgName").value || "You",
    hide_hands: S.hideHands,
    no_calls: S.noCalls,
    auto_win: S.autoWin,
    save_record: $("cfgSave").checked,
  };
  if (seed !== "") body.seed = Number(seed);
  return body;
}

async function startGame(body) {
  stopAuto();
  S.lastGameRequest = body;
  S.recordId = null;
  clearCallouts();
  // Said where the player is looking: on the start screen, or over the last game's board.
  const note = el.start.hidden ? el.status : el.startNote;
  note.textContent = say("starting");
  $("startBtn").disabled = true;
  try {
    const data = await api.createGame(body);
    note.textContent = "";
    if (data.gameId === null) {
      if (data.recordId) await openReplay({ id: data.recordId });
      return;
    }
    S.mode = "play";
    S.gameId = data.gameId;
    remember(data.gameId);
    applyOptions(data.options);
    S.replay = null;
    S.frames = [];
    S.queue.length = 0;
    el.replayBar.hidden = true;
    el.replayTools.hidden = true;
    play(data.frames);
  } catch (err) {
    note.textContent = err.message;
  } finally {
    $("startBtn").disabled = false;
  }
}

el.start.addEventListener("submit", async (e) => {
  e.preventDefault();
  await startGame(collectGameRequest());
});

/** A saved record, or on a page saved with its replay, the replay it carries. */
async function openReplay(record) {
  openDrawer(false);
  stopAuto();
  el.status.textContent = say("loading");
  try {
    const replay = embedded ? embedded.replay : await api.openReplay(record.id);
    S.mode = "replay";
    S.replay = replay;
    S.frames = [];
    S.gameId = null;
    S.queue.length = 0;
    S.viewpoint = replay.humanSeat === null || replay.humanSeat === undefined ? 0 : replay.humanSeat;
    S.showAll = true;
    el.viewpoint.textContent = "";
    replay.seats.forEach((seat, i) => {
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent = seatLabel(i, replay.seats);
      el.viewpoint.append(option);
    });
    el.viewpoint.value = String(S.viewpoint);
    el.showAll.value = S.showAll ? "1" : "0";
    updateAutoButton();
    renderReplayClose();
    el.replayTools.hidden = false;
    el.replayBar.hidden = false;
    el.status.textContent = "";
    await goto(0);
  } catch (err) {
    el.status.textContent = err.message;
  }
}

/** 対局終了: give the game up, once the player says so, and go back to the start screen.
 *  The server forgets it (a full UI saves what was played, as a record). */
$("endBtn").addEventListener("click", async () => {
  if (!S.gameId || !window.confirm(say("confirmEnd"))) return;
  const gameId = S.gameId;
  remember(null);
  showStart();
  await api.endGame(gameId).catch(() => {});
  refreshRecords(); // the game just ended may be among them now
});

/** Closing a record goes back to the game it was opened from, if one is still on. */
$("replayClose").addEventListener("click", async () => {
  if (S.replay && S.replay.replayId) api.closeReplay(S.replay.replayId).catch(() => {});
  const gameId = remembered();
  if (gameId && (await resumeGame(gameId))) return;
  showStart();
});

// ------------------------------------------------------------------ settings

/** The language, the move delay and the toggles are the player's, not one game's: they
 *  are kept in the browser for the next visit. */
const PREFS_KEY = "mahjax.prefs";

function savePrefs() {
  try {
    const prefs = { lang: S.lang, delay: S.delay, hideHands: S.hideHands, noCalls: S.noCalls, autoWin: S.autoWin };
    window.localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch (_) {
    /* private windows and blocked site data: the settings last until the page closes */
  }
}

function loadPrefs() {
  let prefs = {};
  try {
    prefs = JSON.parse(window.localStorage.getItem(PREFS_KEY) || "{}") || {};
  } catch (_) {
    return;
  }
  if (prefs.lang in TEXT) S.lang = prefs.lang;
  if (Number.isFinite(prefs.delay)) setDelay(prefs.delay);
  S.hideHands = prefs.hideHands !== false;
  S.noCalls = prefs.noCalls === true;
  S.autoWin = prefs.autoWin === true;
}

function setDelay(ms) {
  S.delay = ms;
  $("optDelay").value = String(ms);
  $("optDelayValue").textContent = `${S.delay}ms`;
}

$("optDelay").addEventListener("input", (e) => {
  setDelay(Number(e.target.value));
  savePrefs();
});

/** index.html's fixed words: each element keeps its Japanese the first time it
 *  is switched, and takes another language from data-en, data-ko or data-zh
 *  (or data-en-*, data-ko-*, data-zh-*, for an attribute). */
const SWAPPED_ATTRIBUTES = [
  ["title", "[data-en-title]", "Title"],
  ["aria-label", "[data-en-label]", "Label"],
  ["placeholder", "[data-en-placeholder]", "Placeholder"],
];

function applyLang() {
  // Simplified Chinese is tagged as such, so that the browser picks its fonts.
  document.documentElement.lang = S.lang === "zh" ? "zh-CN" : S.lang;
  for (const node of document.querySelectorAll("[data-en]")) {
    if (node.dataset.ja === undefined) node.dataset.ja = node.textContent;
    node.textContent = node.dataset[S.lang] ?? node.dataset.ja;
  }
  for (const [attribute, selector, suffix] of SWAPPED_ATTRIBUTES) {
    for (const node of document.querySelectorAll(selector)) {
      const ja = `ja${suffix}`;
      if (node.dataset[ja] === undefined) node.dataset[ja] = node.getAttribute(attribute) || "";
      node.setAttribute(attribute, node.dataset[`${S.lang}${suffix}`] ?? node.dataset[ja]);
    }
  }
}

/** The language is asked on the start screen and kept in the menu; the two say the same. */
function setLang(lang) {
  S.lang = lang;
  $("optLang").value = lang;
  $("cfgLang").value = lang;
  applyLang();
  updateAutoButton();
  renderStartTitle();
  renderReplayClose();
}

for (const id of ["optLang", "cfgLang"]) {
  $(id).addEventListener("change", (e) => {
    setLang(e.target.value);
    savePrefs();
    if (!embedded) refreshRecords();
    if (!S.current) return;
    // The standings only if they are on screen: a replay opened from them leaves the panel
    // unhidden under a hidden overlay, with a board that has no result to stand on.
    const standings = !el.overlay.hidden && !el.finalPanel.hidden;
    render(S.current);
    if (standings) showFinal(S.current);
  });
}

/** The toggles beside the board: 手牌を隠す (the opponents' hands face down), 鳴きなし (pass
 *  every call but ron) and 自動和了 (take every win). The server plays them; a toggle that
 *  answers the question on screen answers it. */
const TOGGLES = [
  ["optHide", "hideHands", "hide_hands"],
  ["optNoCalls", "noCalls", "no_calls"],
  ["optAutoWin", "autoWin", "auto_win"],
];

function renderToggles() {
  for (const [id, key] of TOGGLES) $(id).setAttribute("aria-pressed", String(S[key]));
}

/** The options of the game on the server, as it reports them. */
function applyOptions(options) {
  if (!options) return;
  for (const [, key] of TOGGLES) {
    if (typeof options[key] === "boolean") S[key] = options[key];
  }
  renderToggles();
}

for (const [id, key, wire] of TOGGLES) {
  $(id).addEventListener("click", async () => {
    S[key] = !S[key];
    renderToggles();
    savePrefs();
    if (!S.gameId) return;
    const gameId = S.gameId;
    try {
      const data = await api.options(gameId, { [wire]: S[key] });
      if (S.gameId !== gameId) return; // ended meanwhile
      if (data.recordId) S.recordId = data.recordId;
      // Nothing answered: the one frame is the position under the new options (the hands
      // turned over or back), drawn unless frames are still waiting to be shown.
      if (!data.advanced) {
        if (!S.queue.length) render(data.frames[0]);
        return;
      }
      // The question still queued to be shown has been answered.
      for (const frame of S.queue) frame.prompt = null;
      play(data.frames);
    } catch (err) {
      el.status.textContent = err.message;
    }
  });
}

el.table.addEventListener("click", (e) => {
  if (e.target.closest(".playable, .choice, button")) return;
  flush();
});

window.addEventListener("resize", () => {
  if (S.current) fit();
  if (el.overlay.hidden) return;
  if (!el.resultPanel.hidden) fitPanel(el.resultPanel, el.resultBody);
  if (!el.finalPanel.hidden) fitPanel(el.finalPanel, el.finalBody);
});

/** Reloading the page should land you back in the game you were playing. */
function remember(gameId) {
  try {
    if (gameId) window.localStorage.setItem("mahjax.game", gameId);
    else window.localStorage.removeItem("mahjax.game");
  } catch (_) {
    /* private windows and blocked site data are fine; the link still works */
  }
}

function remembered() {
  try {
    return window.localStorage.getItem("mahjax.game");
  } catch (_) {
    return null;
  }
}

async function restore() {
  const params = new URLSearchParams(window.location.search);
  const replayId = params.get("replay");
  if (replayId) {
    await openReplay({ id: replayId });
    const at = Number(params.get("frame"));
    if (Number.isInteger(at) && at > 0) await goto(at);
    return;
  }
  const gameId = params.get("game") || remembered();
  if (gameId && (await resumeGame(gameId))) return;
  showStart();
}

/** Back into a game on the server, as it stands. False if it is gone. */
async function resumeGame(gameId) {
  let data;
  try {
    data = await api.getGame(gameId);
  } catch (_) {
    remember(null); // the game is gone; fall back to the start screen
    return false;
  }
  // Deliberately outside the catch: a failure to draw is a bug, not a missing
  // game, and swallowing it here would look like "nothing was saved".
  stopAuto();
  S.mode = "play";
  S.gameId = gameId;
  S.recordId = data.recordId || null;
  S.replay = null;
  S.frames = [];
  S.queue.length = 0;
  el.replayBar.hidden = true;
  el.replayTools.hidden = true;
  el.overlay.hidden = true;
  el.status.textContent = "";
  remember(gameId);
  applyOptions(data.options);
  render(data.frames[0]);
  return true;
}

async function boot() {
  renderStartTitle();
  refreshAgents();
  await restore();
}

async function openEmbedded(node) {
  try {
    embedded = await unpack(node.textContent);
  } catch (err) {
    el.status.textContent = say("cannotOpen", err.message);
    return;
  }
  await openReplay(null);
}

loadPrefs();
setLang(S.lang);
renderToggles();

const carried = $("mahjax-data");
if (carried) {
  openEmbedded(carried);
} else {
  boot();
}
