"""Генератор полного демонстрационного HD-видео «Лаборатория τ (Goldlab)» со звуком + текстовым сценарием.

Запуск:
    python goldlab/goldlab/scripts/make_goldlab_demo.py

Создаёт в папке demo/:
  - goldlab_full_demo.mp4   (1280x720, H.264 + AAC русская озвучка Piper, ~3.5-4.5 мин)
  - goldlab_full_demo_narration.md  (полный текстовый сценарий с таймкодами для переозвучки)
"""
import base64
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "goldlab"))
sys.path.insert(0, str(ROOT))

from http.server import ThreadingHTTPServer
from goldlab.lab import server as gl_server

OUT_DIR = ROOT / "demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "goldlab_full_demo.mp4"
OUT_SCRIPT = OUT_DIR / "goldlab_full_demo_narration.md"

PIPER_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "baddle_piper"
PIPER_EXE = PIPER_DIR / "piper" / "piper.exe"
PIPER_VOICE = PIPER_DIR / "voices" / "ru_RU-irina-medium.onnx"
FPS = 12
W, H = 1440, 810


def find_browser():
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.exists(p):
            return p
    raise RuntimeError("Не найден Chrome или Edge для записи интерфейса")


def synth_piper(text: str, out_wav: Path) -> float:
    """Синтезирует русскую озвучку через Piper; возвращает длительность в секундах."""
    if not (PIPER_EXE.exists() and PIPER_VOICE.exists()):
        # fallback: тишина по расчётной длительности
        dur = max(3.5, len(text) / 14.5)
        sr = 22050
        samples = np.zeros(int(dur * sr), dtype=np.int16)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
            wf.writeframes(samples.tobytes())
        return dur
    proc = subprocess.run(
        [str(PIPER_EXE), "--model", str(PIPER_VOICE), "--output_file", str(out_wav), "--length_scale", "1.02"],
        input=text.encode("utf-8"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


class CDP:
    def __init__(self, url: str):
        u = urlparse(url)
        self.s = socket.create_connection((u.hostname, u.port), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(
            (f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\n"
             f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode()
        )
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.s.recv(4096)
        self.buf = buf.split(b"\r\n\r\n", 1)[1]
        self.cid = 0

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            ch = self.s.recv(65536)
            if not ch:
                raise EOFError("CDP closed")
            self.buf += ch
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send(self, op: int, payload: bytes):
        mask = os.urandom(4)
        ln = len(payload)
        hdr = bytearray([0x80 | op])
        if ln < 126:
            hdr.append(0x80 | ln)
        elif ln < 65536:
            hdr.append(0x80 | 126); hdr.extend(struct.pack("!H", ln))
        else:
            hdr.append(0x80 | 127); hdr.extend(struct.pack("!Q", ln))
        hdr.extend(mask)
        self.s.sendall(bytes(hdr) + bytes(b ^ mask[i & 3] for i, b in enumerate(payload)))

    def call(self, method: str, params=None):
        self.cid += 1
        mid = self.cid
        self._send(1, json.dumps({"id": mid, "method": method, "params": params or {}}).encode())
        while True:
            hdr = self._recv_exact(2)
            op, ln = hdr[0] & 0x0F, hdr[1] & 0x7F
            if ln == 126: ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127: ln = struct.unpack("!Q", self._recv_exact(8))[0]
            data = self._recv_exact(ln)
            if op == 9:
                self._send(10, data)
            elif op == 1:
                msg = json.loads(data.decode("utf-8"))
                if msg.get("id") == mid:
                    return msg.get("result", {})

    def eval(self, expr: str):
        r = self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return r.get("result", {}).get("value")

    def frame_jpg(self) -> bytes:
        r = self.call("Page.captureScreenshot", {"format": "jpeg", "quality": 88})
        return base64.b64decode(r["data"])


SCENES = [
    {
        "id": "01_core_cone",
        "title": "Глава 1. Два правила ядра: десятимерный золотой кристалл и причинный порядок",
        "narration": (
            "Перед вами Лаборатория тау — исследовательский прибор, в котором физика растёт из двух простых строк кода. "
            "Первое правило: событие существует, если его тень в дополнительном пространстве попадает внутрь шара. "
            "Второе правило: событие А раньше события Б, если вектор между ними лежит в световом конусе. "
            "Сейчас на экране построена реальная трёхмерная сетка событий и световой конус центральной точки: синим подсвечено её прошлое, оранжевым — будущее. "
            "Решётка строится над кольцом золотого сечения, поэтому она строго апериодична и не ломает принцип относительности."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="uni"]').click();
            await new Promise(r => setTimeout(r, 120));
            document.querySelector('#u-modes button[data-m="world"]').click();
            await new Promise(r => setTimeout(r, 120));
            document.querySelector('.subseg[data-sub="world"] button[data-sp="w-cone"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('u-crystal').click();
        })()""",
        "wait_js": "!!(UCRY && UCONE && UVIEW === 'crystal')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "02_particles_live",
        "title": "Глава 2. Рождение материи: кварки, атомы и кристаллическая решётка углерода",
        "narration": (
            "Из пяти битов внутренней тени автоматически возникают все шестнадцать состояний одного поколения стандартной модели: кварки трёх цветов, лептоны и их заряды. "
            "В режиме частиц запустим самосборку кристаллической решётки углерода. "
            "Двенадцать выращенных квантовых атомов углерода взаимодействуют через потенциал, вычисленный на самой решётке, и сами собираются в устойчивый трёхмерный кристалл с живыми электронными облаками."
        ),
        "setup_js": """(async () => {
            document.querySelector('#u-modes button[data-m="build"]').click();
            await new Promise(r => setTimeout(r, 150));
            const sel = document.getElementById('u-preset');
            const opt = [...sel.options].find(o => o.value.includes('решётки углерода'));
            if (opt) sel.value = opt.value;
            await uLoadSelectedPreset();
            await new Promise(r => setTimeout(r, 150));
            document.getElementById('u-bar-play').click();
        })()""",
        "wait_js": "!!(URES && UVIEW === 'world')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "03_atoms_periodic",
        "title": "Глава 3. Атомы и таблица Менделеева напрямую из причинного порядка",
        "narration": (
            "Во вкладке Атомы мы решаем многоэлектронную квантовую задачу без подстановки закона Кулона руками — потенциал один делить на эр возникает сам как обратный квадрат оператора порядка. "
            "Перед вами трёхмерное электронное облако атома углерода с шестью электронами. "
            "Этим же методом в лаборатории выращены двадцать первых элементов таблицы Менделеева от водорода до кальция, а прямой расчёт водорода даёт минус тринадцать целых пятьдесят девять сотых электрон-вольта."
        ),
        "setup_js": """(async () => {
            document.querySelector('#u-modes button[data-m="quantum"]').click();
            await new Promise(r => setTimeout(r, 150));
            document.querySelector('#q-targets button[data-qm="carbon"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('u-qgo').click();
        })()""",
        "wait_js": "!!(UQRES && UQRES.cloud && UVIEW === 'qcloud')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "04_twoslit_3d",
        "title": "Глава 4. Квантовые 3D-опыты: интерференция двух щелей",
        "narration": (
            "Перейдём во вкладку трёхмерных квантовых опытов. Здесь волновой пакет летит сквозь две щели прямо по причинным связям четырёхмерного кристалла. "
            "Сверху можно менять импульс и геометрию щелей и пересчитывать опыт вживую. "
            "Ниже прибор строит профиль экрана: кривая кристалла на девяносто восемь процентов совпадает с классической дифракцией Кирхгофа, а при закрытой стенке утечка равна нулю."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="scenes"]').click();
            await new Promise(r => setTimeout(r, 400));
            const el = document.querySelector('lab-scenes');
            if (el && el.shadowRoot) {
                const btns = [...el.shadowRoot.querySelectorAll('.it')];
                const b = btns.find(x => x.textContent.includes('Две щели'));
                if (b) b.click();
            }
        })()""",
        "wait_js": "(() => { const el = document.querySelector('lab-scenes'); return !!(el && el.shadowRoot && el.shadowRoot.querySelector('canvas')); })()",
        "orbit": False,
        "pad_after": 1.0,
    },
]

SCENES += [
    {
        "id": "05_collider_31",
        "title": "Глава 5. Коллайдер: рассеяние двух квантовых волновых пакетов",
        "narration": (
            "В режиме Коллайдер помимо детектора каналов Большого адронного коллайдера работает честное столкновение двух волновых пакетов на кристалле. "
            "Синий налетающий пакет отклоняется в поле тяжёлой жёлтой мишени; линии рисуют траектории центров масс, а прибор измеряет угол рассеяния и минимальное сближение."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="uni"]').click();
            await new Promise(r => setTimeout(r, 150));
            document.querySelector('#u-modes button[data-m="coll"]').click();
            await new Promise(r => setTimeout(r, 150));
            document.querySelector('.subseg[data-sub="coll"] button[data-sp="coll-q"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('u-cflight').click();
        })()""",
        "wait_js": "!!(UFL && UVIEW === 'flight')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "06_bh_gr",
        "title": "Глава 6. Чёрная дыра: аккреционный диск, замедление времени и Хокинг",
        "narration": (
            "Откроем гравитацию и чёрную дыру. На экране видны горизонт событий, фотонная сфера, светящийся аккреционный диск из узлов кристалла, пучок линзированных лучей света и пары излучения Хокинга. "
            "Слева таблица сравнивает замедление времени по общей теории относительности с прямым счётом длиннейших цепочек в нашем кристалле — они совпадают. "
            "А нижний график показывает, что внутри горизонта сингулярности нет: шестимерная стена окна останавливает коллапс и даёт отскок."
        ),
        "setup_js": """(async () => {
            document.querySelector('#u-modes button[data-m="bh"]').click();
            await new Promise(r => setTimeout(r, 150));
            document.querySelector('.subseg[data-sub="bh"] button[data-sp="bh-gr"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('bh-go').click();
        })()""",
        "wait_js": "!!(UBH && UVIEW === 'bh')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "07_bh_crystal",
        "title": "Глава 7. Волновой пакет на 3+1 причинном графе чёрной дыры",
        "narration": (
            "Переключимся на нативный трёхмерный граф чёрной дыры из более чем четырёх тысяч событий. "
            "Красные причинные связи под горизонтом все направлены строго внутрь — ни одна связь не выходит наружу. "
            "Живой волновой пакет втягивается за горизонт, но не сжимается в бесконечную точку, а останавливается у внутреннего шестимерного ядра с конечной плотностью."
        ),
        "setup_js": """(async () => {
            document.querySelector('.subseg[data-sub="bh"] button[data-sp="bh-crys"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('bhc-go').click();
        })()""",
        "wait_js": "!!(UBHC && UVIEW === 'bhc')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "08_cosmo_bog",
        "title": "Глава 8. Космология: рождение тёмной материи D из инфляции",
        "narration": (
            "Теперь космология. В нашей модели тёмная материя — это сверхтяжёлый майорановский фермион без теневых зарядов, защищённый от распада точной симметрией. "
            "Решая уравнения Боголюбова на выходе из инфляции, прибор показывает, как расширяющийся горизонт рождает пары тёмных частиц прямо из вакуума, попадая в наблюдаемую плотность Планка без свободных параметров."
        ),
        "setup_js": """(async () => {
            document.querySelector('#u-modes button[data-m="cosmo"]').click();
            await new Promise(r => setTimeout(r, 150));
            document.querySelector('.subseg[data-sub="cosmo"] button[data-sp="cosmo-bog"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('bog-go').click();
        })()""",
        "wait_js": "!!(UBOG && UVIEW === 'bog')",
        "orbit": True,
        "pad_after": 1.0,
    },
]

SCENES += [
    {
        "id": "09_cosmo_expand",
        "title": "Глава 9. Живое расширение Вселенной: тёмная энергия Λ и гало D",
        "narration": (
            "Запустим бесконечный живой поток расширения Вселенной. "
            "Синие барионы и серые частицы тёмной материи стягивают структуры, а космологическая постоянная ускоряет разлёт. "
            "Два кольца на сцене и график слева позволяют вживую сравнить реальный рост масштаба с уравнением Фридмана и с миром без тёмной материи или без тёмной энергии."
        ),
        "setup_js": """(async () => {
            document.querySelector('.subseg[data-sub="cosmo"] button[data-sp="cosmo-exp"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('co-go').click();
        })()""",
        "wait_js": "!!(UCOS && UVIEW === 'cosmo')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "10_cosmo_lambda",
        "title": "Глава 10. Измерение космологической постоянной Λ в 3+1 ромбе",
        "narration": (
            "Откуда берётся крошечная величина тёмной энергии? "
            "Прибор строит реальный причинный ромб и назначает каждому событию детерминированный знак плюс или минус аш по четырём осям тени. "
            "Золотые и синие знаки почти полностью сокращаются, оставляя статистический остаток корень из эн — он и даёт наблюдаемый порядок космологической постоянной."
        ),
        "setup_js": """(async () => {
            document.querySelector('.subseg[data-sub="cosmo"] button[data-sp="cosmo-lam"]').click();
            await new Promise(r => setTimeout(r, 100));
            document.getElementById('co-lam').click();
        })()""",
        "wait_js": "!!(ULAM && UVIEW === 'lam31')",
        "orbit": True,
        "pad_after": 1.0,
    },
    {
        "id": "11_numbers_proofs",
        "title": "Глава 11. Числа природы и формальные доказательства",
        "narration": (
            "Во вкладке Числа природы собраны итоговые предсказания модели без подгонки калибровочных связей: плотность окна тау в минус третьей, константы сильного и электромагнитного взаимодействия, масса бозона Хиггса сто двадцать пять гигаэлектрон-вольт, спектр водорода и тензорное отношение для спутника Лайтбёрд. "
            "Всё алгебраическое ядро из девяти модулей проверено машиной в системе доказательств Лин четыре без единого пропуска."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="nums"]').click();
        })()""",
        "wait_js": "document.getElementById('t-nums').classList.contains('on')",
        "orbit": False,
        "pad_after": 1.0,
    },
    {
        "id": "12_quantum_and_protos",
        "title": "Глава 12. Прикладные ветки: 10D квантовый компьютер и инженерные прототипы",
        "narration": (
            "Из той же геометрии кристалла выросли и прикладные прототипы: десятимерный волноводный квантовый компьютер с нулевой утечкой, причинный арбитр конкурентных транзакций, кэш с точной причинной инвалидацией без таймаутов и моделирование сверхпроводимости на квазикристалле. "
            "На экране виден граф причинного арбитра: параллельные операции А один и Б один обнаруживаются без единых часов, конфликтная ветка отклоняется со ссылкой на победителя, а после синхронизации узлы сходятся. "
            "Лаборатория тау открыта для воспроизведения и проверки — спасибо за просмотр."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="proto"]').click();
            await new Promise(r => setTimeout(r, 400));
            const el = document.querySelector('lab-prototypes');
            if (el && el.setMode) el.setMode('arbiter', true);
        })()""",
        "wait_js": "(() => { const el = document.querySelector('lab-prototypes'); return !!(el && el.shadowRoot && el.shadowRoot.querySelector('svg')); })()",
        "orbit": False,
        "pad_after": 1.2,
    },
]


def fmt_tc(sec: float) -> str:
    m = int(sec // 60)
    return f"{m:02d}:{sec - m * 60:05.2f}"


def main():
    tmp = Path(tempfile.mkdtemp(prefix="gl_demo_"))
    frames_dir = tmp / "frames"
    audio_dir = tmp / "audio"
    frames_dir.mkdir(); audio_dir.mkdir()

    print(f"[1/4] Синтезирую русскую озвучку Piper ({len(SCENES)} глав)...")
    scene_audio = []
    for sc in SCENES:
        wav_p = audio_dir / f"{sc['id']}.wav"
        dur = synth_piper(sc["narration"], wav_p)
        scene_audio.append((wav_p, dur))
        print(f"  {sc['id']}: {dur:.2f} с")

    print("[2/4] Запускаю сервер Goldlab и Chrome...")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), gl_server.H)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    browser = find_browser()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); cdp_port = sock.getsockname()[1]

    udir = tmp / "chrome_profile"
    proc = subprocess.Popen(
        [
            browser, "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--remote-debugging-port={cdp_port}", f"--user-data-dir={udir}",
            f"--window-size={W},{H}", f"http://127.0.0.1:{port}/",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    ws_url = None
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=1) as r:
                for pg in json.loads(r.read().decode()):
                    if pg.get("type") == "page" and pg.get("webSocketDebuggerUrl"):
                        ws_url = pg["webSocketDebuggerUrl"]; break
            if ws_url: break
        except Exception:
            pass
        time.sleep(0.25)
    assert ws_url, "CDP не ответил"

    cdp = CDP(ws_url)
    cdp.call("Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
    time.sleep(2.0)

    print("[3/4] Записываю сцены вживую...")
    frame_idx, sr_out, cur_t = 0, 22050, 0.0
    full_audio = []
    timeline_md = [
        "# Полный текстовый сценарий демонстрационного видео «Лаборатория τ (Goldlab)»",
        "",
        f"Видеофайл: `demo/{OUT_MP4.name}` (1280×720, {FPS} fps, H.264 + AAC).",
        "Таймкоды точно совпадают с видео — текст подходит и для субтитров, и для переозвучки через любую ИИ.",
        "",
    ]
    try:
        for i, sc in enumerate(SCENES):
            wav_p, speech_dur = scene_audio[i]
            lead_s = 0.55
            tail_s = float(sc.get("pad_after", 1.0))
            total_s = lead_s + speech_dur + tail_s
            n_frames = max(12, int(round(total_s * FPS)))

            print(f"  Сцена {i+1}/{len(SCENES)} [{sc['id']}] -> {total_s:.1f} с ({n_frames} кадров)...", flush=True)
            cdp.eval("if (typeof UORBIT !== 'undefined' && UORBIT) { document.getElementById('u-orbit-btn')?.click(); }")
            cdp.eval(sc["setup_js"])
            for _ in range(90):
                if cdp.eval(sc["wait_js"]):
                    break
                time.sleep(0.35)
            time.sleep(0.45)

            if sc.get("orbit"):
                cdp.eval("if (typeof UORBIT !== 'undefined' && !UORBIT) { document.getElementById('u-orbit-btn')?.click(); }")

            dt_target = 1.0 / FPS
            for k in range(n_frames):
                t0 = time.perf_counter()
                if sc["id"] == "11_numbers_proofs" and k == n_frames // 2:
                    cdp.eval("window.scrollTo({top: 260, behavior: 'smooth'});")
                jpg = cdp.frame_jpg()
                (frames_dir / f"f_{frame_idx:05d}.jpg").write_bytes(jpg)
                frame_idx += 1
                el = time.perf_counter() - t0
                if el < dt_target:
                    time.sleep(dt_target - el)

            if sc["id"] == "11_numbers_proofs":
                cdp.eval("window.scrollTo(0, 0);")

            with wave.open(str(wav_p), "rb") as wf:
                sr_in = wf.getframerate()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                if sr_in != sr_out:
                    idx_rs = np.linspace(0, len(raw) - 1, int(round(len(raw) * sr_out / sr_in))).astype(int)
                    raw = raw[idx_rs]
            seg_len = int(round((n_frames / FPS) * sr_out))
            seg = np.zeros(seg_len, dtype=np.int16)
            start_i = int(round(lead_s * sr_out))
            end_i = min(seg_len, start_i + len(raw))
            seg[start_i:end_i] = raw[:end_i - start_i]
            full_audio.append(seg)

            t_end = cur_t + (n_frames / FPS)
            timeline_md += [
                f"## {sc['title']}",
                f"**Таймкод:** `{fmt_tc(cur_t)} — {fmt_tc(t_end)}` (длительность `{t_end - cur_t:.1f} с`)",
                "",
                sc["narration"],
                "",
            ]
            cur_t = t_end
    finally:
        proc.terminate()
        try: proc.wait(timeout=3)
        except Exception: proc.kill()
        httpd.shutdown()

    print(f"[4/4] Кодирую MP4 ({frame_idx} кадров, {cur_t:.1f} с)...", flush=True)
    master_wav = tmp / "master.wav"
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr_out)
        wf.writeframes(np.concatenate(full_audio).tobytes())

    OUT_SCRIPT.write_text("\n".join(timeline_md), encoding="utf-8")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(frames_dir / "f_%05d.jpg"),
            "-i", str(master_wav),
            "-vf", "scale=1280:720:flags=lanczos",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    shutil.rmtree(tmp, ignore_errors=True)
    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"ГОТОВО: {OUT_MP4} ({mb:.2f} МБ, {cur_t:.1f} с)")
    print(f"СЦЕНАРИЙ: {OUT_SCRIPT}")


if __name__ == "__main__":
    main()
