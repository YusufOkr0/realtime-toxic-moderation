// Canlı yayın sayfası: WebSocket'ten gelen yorumları sohbete ekler, Spark'ın kararı gelince toksik olanı siler.
const $ = (id) => document.getElementById(id);
const list = $("messages");
const MAX_MESSAGES = 120;

const shown = new Map();  // comment_id -> { li, shownAt }
const early = new Map();  // yorumdan önce gelen karar (nadiren olur)
const mine = new Set();   // bu tarayıcıdan gönderilen mesajlar
let total = 0, removed = 0, delaySum = 0;

// Veri setinde kullanıcı adı yok; her yorum için id'den sabit bir takma ad üretilir.
const NICKS = ["tilki", "baykuş", "vaşak", "kartal", "yunus", "panda", "şahin", "kunduz", "martı", "sincap"];
const COLORS = ["#6aabf1", "#f18a59", "#3fd0b0", "#f2c14e", "#ee7fac", "#7bd88f", "#a99cf5", "#ff8a80"];
const hash = (s) => { let h = 0; for (const ch of s) h = (h * 31 + ch.codePointAt(0)) | 0; return Math.abs(h); };
const nickFor = (m) => m.source === "user" ? (m.author || "Misafir") : `${NICKS[hash(m.comment_id) % NICKS.length]}_${hash(m.comment_id) % 1000}`;

function addComment(m) {
  const li = document.createElement("li");
  li.className = "msg" + (mine.has(m.comment_id) ? " mine" : "");
  li.dataset.id = m.comment_id;

  if (m.source === "user") {  // izleyici mesajı: küçük rozet
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = "★";
    badge.title = "Canlı izleyici";
    li.append(badge);
  }
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = nickFor(m);
  name.style.color = COLORS[hash(name.textContent) % COLORS.length];
  const text = document.createElement("span");
  text.textContent = m.text;
  const mark = document.createElement("span");
  mark.className = "mark";
  mark.textContent = "…";
  mark.title = "Model kontrol ediyor";
  li.append(name, text, mark);

  const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 40;
  list.append(li);
  while (list.children.length > MAX_MESSAGES) {
    shown.delete(list.firstElementChild.dataset.id);
    list.firstElementChild.remove();
  }
  if (atBottom || mine.has(m.comment_id)) list.scrollTop = list.scrollHeight;

  shown.set(m.comment_id, { li, shownAt: performance.now() });
  $("st-total").textContent = ++total;
  updateRate();

  if (early.has(m.comment_id)) {
    moderate(early.get(m.comment_id));
    early.delete(m.comment_id);
  }
}

function moderate(d) {
  const entry = shown.get(d.comment_id);
  if (!entry) {  // yorum ekranda değil (sayfa açılmadan önce gelmiş olabilir)
    early.set(d.comment_id, d);
    if (early.size > 500) early.clear();
    return;
  }
  const { li, shownAt } = entry;
  const pct = Math.round(d.probability * 100);

  if (d.prediction !== 1) {
    const mark = li.querySelector(".mark");
    mark.textContent = "✓";
    mark.classList.add("ok");
    mark.title = `Temiz · toksik olasılığı %${pct}`;
    return;
  }

  const secs = (performance.now() - shownAt) / 1000;
  removed += 1;
  delaySum += secs;
  $("st-removed").textContent = removed;
  $("st-delay").textContent = (delaySum / removed).toFixed(1) + " sn";
  updateRate();

  li.classList.add("flash");
  setTimeout(() => {
    const isMine = li.classList.contains("mine");
    li.className = "msg removed" + (isMine ? " mine" : "");
    const note = document.createElement("small");
    note.textContent = `toksik olasılığı %${pct} · ${secs.toFixed(1)} sn sonra kaldırıldı`;
    li.replaceChildren(
      isMine ? "🛡️ Mesajın toksik bulunduğu için kaldırıldı" : "🛡️ Bu mesaj moderasyon tarafından kaldırıldı",
      note,
    );
  }, 450);
}

function updateRate() {
  if (total) $("st-rate").textContent = "%" + ((removed / total) * 100).toFixed(1);
}

function setStatus(text, on) {
  $("st-status").textContent = text;
  $("st-status").classList.toggle("on", on);
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => setStatus("bağlı", true);
  ws.onclose = () => { setStatus("yeniden bağlanıyor…", false); setTimeout(connect, 2000); };
  ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === "comment") addComment(ev);
    else if (ev.type === "moderation") moderate(ev);
    else if (ev.type === "viewers") setViewers(ev.count);
  };
}

// ------------------------------------------------------------ mesaj gönderme
$("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  $("text").value = "";
  const hint = $("hint");
  try {
    const res = await fetch("/api/comments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, author: $("author").value.trim() || "Misafir" }),
    });
    if (!res.ok) throw new Error(res.status);
    const { comment_id } = await res.json();
    mine.add(comment_id);
    shown.get(comment_id)?.li.classList.add("mine");  // WebSocket bazen POST cevabından önce gelir
    hint.textContent = "Gönderildi · Kafka → Spark yolunda…";
    hint.classList.remove("error");
  } catch {
    hint.textContent = "Mesaj gönderilemedi. Sistem çalışıyor mu?";
    hint.classList.add("error");
  }
});

// ------------------------------------------------------------ sayfa süsleri
// Sol menüdeki diğer kanallar yalnızca görünüş içindir; ilk kanal bu yayın.
const CHANNELS = [
  ["VeriAnalitiği", "Bilim & Teknoloji", null, "#7c6cf0"],
  ["KodlaGel", "Yazılım ve Oyun Geliştirme", "2,4B", "#2f9e8f"],
  ["GeceYarısıOyun", "Strateji Oyunları", "8,1B", "#e5484d"],
  ["SpektrumMüzik", "Müzik", "1,2B", "#d6409f"],
  ["KahveVeKod", "Sohbet", "640", "#c9862b"],
  ["PikselAtölye", "Sanat", "917", "#3e8ed0"],
  ["SahaAnalizi", "Spor", "3,3B", "#46a758"],
];
for (const [name, cat, viewers, color] of CHANNELS) {
  const li = document.createElement("li");
  if (!viewers) li.className = "current";
  li.innerHTML = `<div class="avatar" style="--c:${color}">${(name.match(/[A-ZÇĞİÖŞÜ]/g) || [name[0]]).slice(0, 2).join("")}</div>
    <div class="ch-text"><div class="ch-name"></div><div class="ch-cat"></div></div>
    <div class="ch-viewers"><span class="dot"></span><span class="n"></span></div>`;
  li.querySelector(".ch-name").textContent = name;
  li.querySelector(".ch-cat").textContent = cat;
  li.querySelector(".n").textContent = viewers ?? "0";
  if (!viewers) li.querySelector(".n").id = "viewers3";
  li.title = name;
  $("channels").append(li);
}
const setViewers = (n) => ["viewers", "viewers2", "viewers3"].forEach((id) => ($(id).textContent = n));

const startedAt = Date.now();
setInterval(() => {
  const s = Math.floor((Date.now() - startedAt) / 1000);
  $("uptime").textContent = [s / 3600, (s / 60) % 60, s % 60].map((v) => String(Math.floor(v)).padStart(2, "0")).join(":");
}, 1000);

$("follow").addEventListener("click", (e) => {
  const on = e.currentTarget.classList.toggle("following");
  e.currentTarget.textContent = on ? "♥ Takip ediliyor" : "♡ Takip et";
});

// ------------------------------------------------------------ yayın sahnesi
// media/stream.mp4 varsa o oynar; yoksa canvas üzerinde çizilen animasyonlu sahne gösterilir.
const canvas = $("scene");
const ctx = canvas.getContext("2d");
const blobs = [210, 190, 265, 330, 25, 160].map((hue) => ({
  hue, x: Math.random(), y: Math.random(), r: 0.25 + Math.random() * 0.2,
  vx: (Math.random() - 0.5) * 0.0008, vy: (Math.random() - 0.5) * 0.0008,
}));

function drawScene(t) {
  const w = (canvas.width = canvas.clientWidth * devicePixelRatio);
  const h = (canvas.height = canvas.clientHeight * devicePixelRatio);
  ctx.fillStyle = "#0b1020";
  ctx.fillRect(0, 0, w, h);

  ctx.globalCompositeOperation = "lighter";
  for (const b of blobs) {
    b.x += b.vx; b.y += b.vy;
    if (b.x < 0 || b.x > 1) b.vx *= -1;
    if (b.y < 0 || b.y > 1) b.vy *= -1;
    const g = ctx.createRadialGradient(b.x * w, b.y * h, 0, b.x * w, b.y * h, b.r * w);
    g.addColorStop(0, `hsla(${b.hue}, 80%, 60%, .35)`);
    g.addColorStop(1, `hsla(${b.hue}, 80%, 60%, 0)`);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }
  ctx.globalCompositeOperation = "source-over";

  // ekolayzer çubukları
  const bars = 48, bw = w / bars;
  ctx.fillStyle = "rgba(255, 255, 255, .18)";
  for (let i = 0; i < bars; i++) {
    const v = 0.5 + 0.5 * Math.sin(t / 380 + i * 0.55) * Math.sin(t / 970 + i * 0.21);
    const bh = h * 0.04 + v * h * 0.14;
    ctx.fillRect(i * bw + bw * 0.2, h - bh, bw * 0.6, bh);
  }

  ctx.textAlign = "center";
  ctx.fillStyle = "rgba(255, 255, 255, .94)";
  ctx.font = `600 ${h * 0.07}px system-ui, sans-serif`;
  ctx.fillText("Canlı Toksik Yorum Moderasyonu", w / 2, h * 0.42);
  ctx.fillStyle = "rgba(255, 255, 255, .7)";
  ctx.font = `${h * 0.038}px system-ui, sans-serif`;
  ctx.fillText("Kafka · Spark Structured Streaming · MLlib", w / 2, h * 0.52);
  ctx.font = `${h * 0.034}px ui-monospace, monospace`;
  ctx.fillText(new Date().toLocaleTimeString("tr-TR"), w / 2, h * 0.61);

  requestAnimationFrame(drawScene);
}

fetch("/media/stream.mp4", { method: "HEAD" })
  .then((r) => {
    if (!r.ok) throw new Error();
    const video = $("video");
    video.src = "/media/stream.mp4";
    video.hidden = false;
    canvas.hidden = true;
  })
  .catch(() => requestAnimationFrame(drawScene));

connect();
