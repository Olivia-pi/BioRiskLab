// Records the one-minute walkthrough of this page, with captions and an .srt file.
// Needs Google Chrome, ffmpeg and `npm install puppeteer-core`. Usage: node demo/record.mjs [out_dir]
// Numbers in the captions are read from the page while recording.
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import puppeteer from 'puppeteer-core';

const NAME = 'biorisklab_demo_1min';
const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(process.argv[2] || here), W = 1280, H = 720, BAR = 90, FPS = 25;
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const srt = (t) => new Date(Math.round(t * 1000)).toISOString().slice(11, 23).replace('.', ',');

const browser = await puppeteer.launch({ executablePath: CHROME, headless: 'new', defaultViewport: { width: W, height: H + BAR }, args: ['--hide-scrollbars', '--lang=zh-CN'] });
const page = await browser.newPage();
page.on('pageerror', (e) => { console.error('pageerror', e.message); process.exitCode = 1; });
await page.goto(pathToFileURL(path.join(here, 'index.html')).href);
await page.evaluate((h) => {
  document.body.style.paddingBottom = h + 'px';
  const bar = Object.assign(document.createElement('div'), { id: '__cap' });
  bar.style.cssText = `position:fixed;left:0;right:0;bottom:0;height:${h}px;z-index:99999;background:#15171c;color:#fff;font:500 25px/1.4 "PingFang SC",sans-serif;display:flex;align-items:center;justify-content:center;text-align:center;padding:0 60px;box-sizing:border-box`;
  const dot = Object.assign(document.createElement('div'), { id: '__dot' });
  dot.style.cssText = 'position:fixed;width:26px;height:26px;margin:-13px 0 0 -13px;border-radius:50%;background:rgba(230,80,40,.45);border:2px solid #e65028;box-sizing:border-box;z-index:99998;left:640px;top:400px;transition:left .45s,top .45s,transform .15s;pointer-events:none';
  document.body.append(bar, dot);
}, BAR);

// keep the newest screencast frame and write it to ffmpeg at a constant rate
const mp4 = path.join(out, NAME + '.mp4');
const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-', '-vf', `scale=${W}:${H + BAR}`, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-movflags', '+faststart', mp4]);
const cdp = await page.createCDPSession(); let last = null;
cdp.on('Page.screencastFrame', (f) => { last = Buffer.from(f.data, 'base64'); cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {}); });
await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 88, maxWidth: W, maxHeight: H + BAR });
await sleep(400);
const t0 = Date.now(), cues = []; let frames = 0;
const tick = setInterval(() => { const due = Math.floor((Date.now() - t0) / 1000 * FPS); while (last && frames < due) { ff.stdin.write(last); frames++; } }, 20);
const now = () => (Date.now() - t0) / 1000;

const say = async (text, ms) => {
  if (cues.length) cues.at(-1).end = now();
  cues.push({ start: now(), text });
  await page.evaluate((t) => { document.getElementById('__cap').textContent = t; }, text); await sleep(ms);
};
const point = async (find) => { // move the marker to an element, then return its handle
  const el = await page.evaluateHandle(find); await el.evaluate((e) => e.scrollIntoView({ block: 'nearest', behavior: 'smooth' })); await sleep(350);
  await el.evaluate((e) => { const b = e.getBoundingClientRect(), d = document.getElementById('__dot'); d.style.left = b.x + b.width / 2 + 'px'; d.style.top = b.y + b.height / 2 + 'px'; });
  await sleep(550); return el;
};
const press = async (find, ms = 700) => { const el = await point(find); await el.evaluate((e) => { const d = document.getElementById('__dot'); d.style.transform = 'scale(.6)'; setTimeout(() => { d.style.transform = ''; }, 180); e.click(); }); await sleep(ms); };
const slide = async (id, to) => { // drag a range input so the change is visible
  await point(`document.getElementById('${id}')`); const a = await page.$eval('#' + id, (e) => +e.value), step = await page.$eval('#' + id, (e) => +e.step), n = Math.round(Math.abs(to - a) / step);
  for (let i = 1; i <= n; i++) { await page.$eval('#' + id, (e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); }, a + (to - a) * i / n); await sleep(900 / n); }
};
const text = (sel) => page.$eval(sel, (e) => e.textContent.trim());

const btn = (id, label) => `[...[...document.querySelectorAll('.row')].find((r) => r.textContent.startsWith('${id}')).querySelectorAll('button')].find((b) => b.textContent === '${label}')`;
const log = () => text('#log');
await say('把钱分给十个候选药物，风险就分散了吗？如果它们押的是同一个假设，未必。', 5000);
await point(`document.getElementById('p0c')`);
await say(`十个项目全都不成的概率：互不相关时 ${await text('#p0i')}，关联强度 0.4 时 ${await text('#p0c')}。`, 5000);
await slide('rho', 0.8);
await say(`关联调到 0.8，这个概率升到 ${await text('#p0c')}。平均成功的个数一点没变。`, 4800);
await slide('rho', 0.4);
await say('启动 P01。它和 P02、P03、P04 押的是同一个靶点。', 600);
await press(btn('P01', '启动'), 2200);
await say('第一种坏消息：招募受阻。只多花钱，别的项目都不变。', 300);
await press(btn('P01', '招募受阻'), 3600);
await say('第二种坏消息：药效失败。这回同一个靶点的项目一起下调。', 300);
await press(btn('P01', '药效失败'), 2600);
await say(await log(), 5200);
await point(`document.getElementById('next')`);
await say('剩下的钱投给谁？只看单个成功率，还在投靶点 A；考虑关联以后，先投 B 和 C。', 6000);
await point(`document.getElementById('def')`);
await page.select('#def', 'ti'); await sleep(300);
await say('什么算同一个假设，也可以换。要求适应症也相同时，只有 P03 跟着 P01 下降。', 5600);
await say('BioRiskLab：全部是合成项目，不预测真实疗效。github.com/Olivia-pi/BioRiskLab', 4200);

cues.at(-1).end = now(); clearInterval(tick); await cdp.send('Page.stopScreencast'); ff.stdin.end();
await new Promise((r) => ff.on('close', r)); await browser.close();
fs.writeFileSync(mp4.replace('.mp4', '.srt'), cues.map((c, i) => `${i + 1}\n${srt(c.start)} --> ${srt(c.end)}\n${c.text}\n`).join('\n'));
console.log(mp4, now().toFixed(1) + 's');
