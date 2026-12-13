"""Генератор полного демонстрационного HD-видео «Лаборатория τ (Goldlab)» (RU и EN) со звуком + текстовым сценарием.

Запуск:
    python goldlab/goldlab/scripts/make_goldlab_demo.py --lang ru
    python goldlab/goldlab/scripts/make_goldlab_demo.py --lang en
    python goldlab/goldlab/scripts/make_goldlab_demo.py --lang both

Создаёт в папке demo/:
  - goldlab_full_demo.mp4 / goldlab_full_demo_en.mp4 (1280x720, H.264 + AAC Piper)
  - goldlab_full_demo_narration.md / goldlab_full_demo_en_narration.md (таймкоды + текст)
"""
import argparse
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

PIPER_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "baddle_piper"
PIPER_EXE = PIPER_DIR / "piper" / "piper.exe"
VOICES = {
    "ru": PIPER_DIR / "voices" / "ru_RU-irina-medium.onnx",
    "en": PIPER_DIR / "voices" / "en_US-lessac-medium.onnx",
}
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
    raise RuntimeError("Chrome or Edge not found")


def synth_piper(text: str, out_wav: Path, lang: str = "ru") -> float:
    """Синтезирует озвучку через Piper (RU или EN); возвращает длительность в секундах."""
    voice = VOICES.get(lang, VOICES["ru"])
    if not (PIPER_EXE.exists() and voice.exists()):
        dur = max(3.5, len(text) / 14.5)
        sr = 22050
        samples = np.zeros(int(dur * sr), dtype=np.int16)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
            wf.writeframes(samples.tobytes())
        return dur
    lscale = "1.02" if lang == "ru" else "1.00"
    subprocess.run(
        [str(PIPER_EXE), "--model", str(voice), "--output_file", str(out_wav), "--length_scale", lscale],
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
        "title_en": "Chapter 1. Two Core Rules: 10D Golden Quasicrystal and Causal Order",
        "narration": (
            "Перед вами Лаборатория тау — исследовательский прибор, в котором физика растёт из двух простых строк кода. "
            "Первое правило: событие существует, если его тень в дополнительном пространстве попадает внутрь шара. "
            "Второе правило: событие А раньше события Б, если вектор между ними лежит в световом конусе. "
            "Сейчас на экране построена реальная трёхмерная сетка событий и световой конус центральной точки: синим подсвечено её прошлое, оранжевым — будущее. "
            "Решётка строится над кольцом золотого сечения, поэтому она строго апериодична и не ломает принцип относительности."
        ),
        "narration_en": (
            "Welcome to Laboratory Tau — an interactive scientific instrument where physics grows from two simple lines of code. "
            "First rule: an event exists if its shadow in an extra space falls inside a sphere. "
            "Second rule: event A precedes event B if the vector between them lies inside the light cone. "
            "On screen you see a real three-dimensional event lattice and the light cone of its central point: blue marks its causal past, and orange marks its future. "
            "Because the lattice is built over the golden ratio ring, it is strictly aperiodic and preserves exact discrete Lorentz symmetry."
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
        "title_en": "Chapter 2. Emergence of Matter: Quarks, Atoms, and a Carbon Crystal Lattice",
        "narration": (
            "Из пяти битов внутренней тени автоматически возникают все шестнадцать состояний одного поколения стандартной модели: кварки трёх цветов, лептоны и их заряды. "
            "В режиме частиц запустим самосборку кристаллической решётки углерода. "
            "Двенадцать выращенных квантовых атомов углерода взаимодействуют через потенциал, вычисленный на самой решётке, и сами собираются в устойчивый трёхмерный кристалл с живыми электронными облаками."
        ),
        "narration_en": (
            "From five internal shadow bits, all sixteen states of a Standard Model generation emerge automatically: three-color quarks, leptons, and their exact electric charges. "
            "In Particle mode, let us launch the self-assembly of a carbon crystal lattice. "
            "Twelve grown quantum carbon atoms interact through a crystal-native interatomic potential and assemble themselves into a stable three-dimensional lattice carrying live electron clouds."
        ),
        "setup_js": """(async () => {
            document.querySelector('#u-modes button[data-m="build"]').click();
            await new Promise(r => setTimeout(r, 150));
            const sel = document.getElementById('u-preset');
            const opt = [...sel.options].find(o => o.value.includes('решётки углерода') || o.value.includes('C×12'));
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
        "title_en": "Chapter 3. Atoms and the Periodic Table Directly from Causal Order",
        "narration": (
            "Во вкладке Атомы мы решаем многоэлектронную квантовую задачу без подстановки закона Кулона руками — потенциал один делить на эр возникает сам как обратный квадрат оператора порядка. "
            "Перед вами трёхмерное электронное облако атома углерода с шестью электронами. "
            "Этим же методом в лаборатории выращены двадцать первых элементов таблицы Менделеева от водорода до кальция, а прямой расчёт водорода даёт минус тринадцать целых пятьдесят девять сотых электрон-вольта."
        ),
        "narration_en": (
            "In the Atoms tab we solve the multi-electron quantum problem without putting Coulomb's law in by hand: the one-over-r potential emerges directly as the inverse square of the causal order operator. "
            "Here you see the three-dimensional electron cloud of a six-electron carbon atom. "
            "Using the exact same solver, the laboratory grows the first twenty elements of the periodic table from hydrogen to calcium, and a direct hydrogen calculation gives minus thirteen point five nine electron-volts."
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
        "title_en": "Chapter 4. Quantum 3D Experiments: Double-Slit Interference",
        "narration": (
            "Перейдём во вкладку трёхмерных квантовых опытов. Сейчас в реальном времени проигрывается полёт волнового пакета сквозь две щели прямо по причинным связям четырёхмерного кристалла. "
            "Сверху можно менять импульс и геометрию щелей и пересчитывать опыт вживую. "
            "Ниже прибор строит профиль экрана: кривая кристалла на девяносто восемь процентов совпадает с классической дифракцией Кирхгофа, а при закрытой стенке утечка равна нулю."
        ),
        "narration_en": (
            "Let us open the three-dimensional quantum experiments tab. Playing live right now is a wave packet propagating through two slits directly along the causal links of a four-dimensional crystal. "
            "Above the viewport you can tune momentum and slit geometry and recompute the experiment live. "
            "Below, the detector plots the screen profile: the crystal curve matches classical Kirchhoff diffraction at ninety-eight percent, while a closed wall has strictly zero leakage."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="scenes"]').click();
            await new Promise(r => setTimeout(r, 450));
            const el = document.querySelector('lab-scenes');
            if (el && el.shadowRoot) {
                const btns = [...el.shadowRoot.querySelectorAll('.it')];
                const b = btns.find(x => x.textContent.includes('Две щели') || x.textContent.includes('Double Slit'));
                if (b) b.click();
            }
        })()""",
        "wait_js": """(() => {
            const el = document.querySelector('lab-scenes');
            if (!el || !el.shadowRoot) return false;
            const c = el.shadowRoot.querySelector('canvas');
            const f = el.shadowRoot.getElementById('v3f');
            const p = el.shadowRoot.getElementById('v3play');
            if (!(c && f && +f.max > 0 && p)) return false;
            if (!p.textContent.includes('❚❚')) p.click();
            return true;
        })()""",
        "orbit": False,
        "pad_after": 1.0,
    },
]

SCENES += [
    {
        "id": "05_collider_31",
        "title": "Глава 5. Коллайдер: рассеяние двух квантовых волновых пакетов",
        "title_en": "Chapter 5. Collider: Scattering of Two Quantum Wave Packets",
        "narration": (
            "В режиме Коллайдер помимо детектора каналов Большого адронного коллайдера работает честное столкновение двух волновых пакетов на кристалле. "
            "Синий налетающий пакет отклоняется в поле тяжёлой жёлтой мишени; линии рисуют траектории центров масс, а прибор измеряет угол рассеяния и минимальное сближение."
        ),
        "narration_en": (
            "In Collider mode, alongside the Large Hadron Collider channel detector, we run an exact two-body wave-packet scattering on the crystal. "
            "The incoming blue packet deflects in the field of the heavy yellow target; lines trace their centers of mass while the instrument measures the scattering angle and closest approach."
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
        "title_en": "Chapter 6. Black Hole: Accretion Disk, Time Dilation, and Hawking Radiation",
        "narration": (
            "Откроем гравитацию и чёрную дыру. На экране видны горизонт событий, фотонная сфера, светящийся аккреционный диск из узлов кристалла, пучок линзированных лучей света и пары излучения Хокинга. "
            "Слева таблица сравнивает замедление времени по общей теории относительности с прямым счётом длиннейших цепочек в нашем кристалле — они совпадают. "
            "А нижний график показывает, что внутри горизонта сингулярности нет: шестимерная стена окна останавливает коллапс и даёт отскок."
        ),
        "narration_en": (
            "Now let us open gravity and the black hole. On screen we see the event horizon, the photon sphere, a glowing accretion disk built from crystal nodes, gravitationally lensed light rays, and Hawking radiation pairs. "
            "The table on the left compares general-relativistic time dilation with direct longest-chain counting on our crystal — and they match. "
            "The bottom plot shows there is no singularity inside the horizon: a six-dimensional window wall halts collapse and produces a bounce."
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
        "title_en": "Chapter 7. Wave Packet on a 3+1 Causal Black-Hole Graph",
        "narration": (
            "Переключимся на нативный трёхмерный граф чёрной дыры из более чем четырёх тысяч событий. "
            "Красные причинные связи под горизонтом все направлены строго внутрь — ни одна связь не выходит наружу. "
            "Живой волновой пакет втягивается за горизонт, но не сжимается в бесконечную точку, а останавливается у внутреннего шестимерного ядра с конечной плотностью."
        ),
        "narration_en": (
            "Switching to the native three-dimensional causal black-hole graph of more than four thousand events. "
            "Every red causal link inside the horizon points strictly inward — not a single link escapes outward. "
            "A live wave packet is drawn across the horizon, yet instead of collapsing to an infinite point it settles at the inner six-dimensional core with finite density."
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
        "title_en": "Chapter 8. Cosmology: Gravitational Production of Dark Matter D",
        "narration": (
            "Теперь космология. В нашей модели тёмная материя — это сверхтяжёлый майорановский фермион без теневых зарядов, защищённый от распада точной симметрией. "
            "Решая уравнения Боголюбова на выходе из инфляции, прибор показывает, как расширяющийся горизонт рождает пары тёмных частиц прямо из вакуума, попадая в наблюдаемую плотность Планка без свободных параметров."
        ),
        "narration_en": (
            "Next is cosmology. In our model, dark matter is a superheavy Majorana fermion carrying zero shadow charges, protected from decay by an exact symmetry. "
            "Solving the Bogoliubov equations at the end of inflation, the instrument animates how the expanding horizon produces dark-matter pairs directly from the vacuum, matching the Planck density without free parameters."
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
        "title_en": "Chapter 9. Live Expansion of the Universe: Dark Energy Λ and Dark Halos D",
        "narration": (
            "Запустим бесконечный живой поток расширения Вселенной. "
            "Синие барионы и серые частицы тёмной материи стягивают структуры, а космологическая постоянная ускоряет разлёт. "
            "Два кольца на сцене и график слева позволяют вживую сравнить реальный рост масштаба с уравнением Фридмана и с миром без тёмной материи или без тёмной энергии."
        ),
        "narration_en": (
            "Now let us launch the continuous live stream of cosmic expansion. "
            "Blue baryons and gray dark-matter particles pull structures together, while the cosmological constant accelerates the expansion. "
            "The two reference rings on screen and the curve on the left let you compare live scale growth against the Friedmann equation and worlds without dark matter or dark energy."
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
        "title_en": "Chapter 10. Measuring the Cosmological Constant Λ in a 3+1 Causal Diamond",
        "narration": (
            "Откуда берётся крошечная величина тёмной энергии? "
            "Прибор строит реальный причинный ромб и назначает каждому событию детерминированный знак плюс или минус аш по четырём осям тени. "
            "Золотые и синие знаки почти полностью сокращаются, оставляя статистический остаток корень из эн — он и даёт наблюдаемый порядок космологической постоянной."
        ),
        "narration_en": (
            "Where does the tiny value of dark energy come from? "
            "The instrument builds a real causal diamond and assigns every event a deterministic plus or minus h-bar sign across all four shadow axes. "
            "Gold and blue signs nearly cancel out, leaving a statistical square-root-of-N remainder that matches the observed scale of the cosmological constant."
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
        "title_en": "Chapter 11. Constants of Nature and Machine-Checked Proofs in Lean 4",
        "narration": (
            "Во вкладке Числа природы собраны итоговые предсказания модели без подгонки калибровочных связей: плотность окна тау в минус третьей, константы сильного и электромагнитного взаимодействия, масса бозона Хиггса сто двадцать пять гигаэлектрон-вольт, спектр водорода и тензорное отношение для спутника Лайтбёрд. "
            "Всё алгебраическое ядро из девяти модулей проверено машиной в системе доказательств Лин четыре без единого пропуска."
        ),
        "narration_en": (
            "The Nature Numbers tab summarizes the model's zero-free-coupling predictions: the window density tau to the minus three, strong and electromagnetic couplings, the one hundred twenty-five GeV Higgs mass, the hydrogen spectrum, and the tensor-to-scalar ratio testable by LiteBIRD. "
            "The entire algebraic core of nine modules is machine-verified in the Lean 4 proof assistant with zero sorry placeholders."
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
        "title": "Глава 12. Прикладные прототипы: 10D квантовый компьютер, Арбитр и Кэш DAG",
        "title_en": "Chapter 12. Applied Prototypes: 10D Quantum Computer, DAG Arbiter, and DAG Cache",
        "narration": (
            "Из той же геометрии кристалла выросли прикладные прототипы: десятимерный волноводный квантовый компьютер с нулевой утечкой, причинный арбитр конкурентных транзакций, кэш с точной причинной инвалидацией без таймаутов и моделирование сверхпроводимости на квазикристалле. "
            "На экране виден граф причинного арбитра: параллельные операции А один и Б один обнаруживаются без единых часов, конфликтная ветка отклоняется со ссылкой на победителя, а после синхронизации узлы сходятся."
        ),
        "narration_en": (
            "The same crystal geometry also produced applied prototypes: a zero-leakage ten-dimensional waveguide quantum computer, a causal arbiter for concurrent transactions, a cache with exact causal invalidation without timeouts, and quasicrystal superconductivity modeling. "
            "On screen is the causal arbiter graph: concurrent operations A1 and B1 are detected without shared clocks, the losing branch is rejected with a direct pointer to the winner, and after sync both nodes converge."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="proto"]').click();
            await new Promise(r => setTimeout(r, 400));
            const el = document.querySelector('lab-prototypes');
            if (el && el.setMode) el.setMode('arbiter', true);
        })()""",
        "wait_js": "(() => { const el = document.querySelector('lab-prototypes'); return !!(el && el.shadowRoot && el.shadowRoot.querySelector('svg')); })()",
        "orbit": False,
        "pad_after": 1.0,
    },
    {
        "id": "13_baddle_wavememory",
        "title": "Глава 13. Экосистема: волновое мышление Baddle и открытая библиотека WaveMemory",
        "title_en": "Chapter 13. Ecosystem: Baddle Wave Cognition and Open-Source WaveMemory",
        "narration": (
            "Наконец, та же физика волн на десятимерном золотом кристалле легла в основу двух отдельных проектов в области искусственного интеллекта. "
            "Первый — исследовательский проект Бэдл: архитектура искусственного мышления и памяти, где образы, речь, зрение и движения живут не в таблицах и матрицах весов, а в единой бегущей волне на кристалле — с рабочей памятью, консолидацией во сне и без хранения текста внутри связей. "
            "Второй проект — открытая библиотека ВейвМемори, уже доступная к установке командой пип инстолл вейвмемори на ПайПай и на Гитхабе. "
            "Она даёт любой локальной языковой модели долговременную направленную память в десяти мегабайтах оперативной памяти без векторных баз и видеокарты — со сном, композиционным поиском и волновой транзитивностью. "
            "Лаборатория тау открыта для воспроизведения и проверки — спасибо за просмотр."
        ),
        "narration_en": (
            "Finally, the very same wave physics on a ten-dimensional golden quasicrystal inspired two standalone projects in artificial intelligence. "
            "The first is Baddle — a research cognitive architecture where thoughts, speech, vision, and motor control live not in weight matrices or lookup tables, but as a single propagating wave on the crystal, with working memory, sleep consolidation, and text-free sensory recall. "
            "The second is WaveMemory — a lightweight open-source Python library already available to install via pip install wavememory on PyPI and GitHub. "
            "It gives any local language model persistent directional long-term memory in just ten megabytes of RAM, with no vector database or GPU required — including sleep consolidation, compositional recall, and multi-hop wave transitivity. "
            "Laboratory Tau is open for reproduction and verification — thank you for watching."
        ),
        "setup_js": """(async () => {
            document.querySelector('#nav button[data-t="qc"]').click();
            await new Promise(r => setTimeout(r, 450));
        })()""",
        "wait_js": "document.getElementById('t-qc').classList.contains('on')",
        "orbit": False,
        "pad_after": 1.4,
    },
]


def fmt_tc(sec: float) -> str:
    m = int(sec // 60)
    return f"{m:02d}:{sec - m * 60:05.2f}"


def record_lang(lang: str):
    is_en = (lang == "en")
    out_mp4 = OUT_DIR / ("goldlab_full_demo_en.mp4" if is_en else "goldlab_full_demo.mp4")
    out_script = OUT_DIR / ("goldlab_full_demo_en_narration.md" if is_en else "goldlab_full_demo_narration.md")

    tmp = Path(tempfile.mkdtemp(prefix=f"gl_demo_{lang}_"))
    frames_dir = tmp / "frames"
    audio_dir = tmp / "audio"
    frames_dir.mkdir(); audio_dir.mkdir()

    print(f"[{lang.upper()} 1/4] Synthesizing Piper audio ({len(SCENES)} chapters)...", flush=True)
    scene_audio = []
    for sc in SCENES:
        txt = sc["narration_en"] if is_en else sc["narration"]
        wav_p = audio_dir / f"{sc['id']}.wav"
        dur = synth_piper(txt, wav_p, lang=lang)
        scene_audio.append((wav_p, dur))
        print(f"  {sc['id']}: {dur:.2f} s", flush=True)

    print(f"[{lang.upper()} 2/4] Starting Goldlab server and Chrome...", flush=True)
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
    assert ws_url, "CDP did not respond"

    cdp = CDP(ws_url)
    cdp.call("Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
    time.sleep(2.0)

    if is_en:
        cdp.eval("if (window.GL_I18N) window.GL_I18N.setLang('en');")
        time.sleep(0.4)

    print(f"[{lang.upper()} 3/4] Recording live scenes...", flush=True)
    frame_idx, sr_out, cur_t = 0, 22050, 0.0
    full_audio = []
    if is_en:
        timeline_md = [
            "# Full Narration Script — Laboratory τ (Goldlab) Demo Video",
            "",
            f"Video file: `demo/{out_mp4.name}` (1280×720, {FPS} fps, H.264 + AAC).",
            "Timecodes match the video precisely — ready for subtitles or AI voice-over re-dubbing.",
            "",
        ]
    else:
        timeline_md = [
            "# Полный текстовый сценарий демонстрационного видео «Лаборатория τ (Goldlab)»",
            "",
            f"Видеофайл: `demo/{out_mp4.name}` (1280×720, {FPS} fps, H.264 + AAC).",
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

            print(f"  [{lang.upper()}] Scene {i+1}/{len(SCENES)} [{sc['id']}] -> {total_s:.1f} s ({n_frames} frames)...", flush=True)
            cdp.eval("if (typeof UORBIT !== 'undefined' && UORBIT) { document.getElementById('u-orbit-btn')?.click(); }")
            cdp.eval(sc["setup_js"])
            for _ in range(90):
                if cdp.eval(sc["wait_js"]):
                    break
                time.sleep(0.35)
            time.sleep(0.45)

            if is_en:
                cdp.eval("if (window.GL_I18N) window.GL_I18N.refresh();")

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
            title = sc["title_en"] if is_en else sc["title"]
            narr = sc["narration_en"] if is_en else sc["narration"]
            tc_lbl = "**Timecode:**" if is_en else "**Таймкод:**"
            dur_lbl = "duration" if is_en else "длительность"
            unit_lbl = "s" if is_en else "с"
            timeline_md += [
                f"## {title}",
                f"{tc_lbl} `{fmt_tc(cur_t)} — {fmt_tc(t_end)}` ({dur_lbl} `{t_end - cur_t:.1f} {unit_lbl}`)",
                "",
                narr,
                "",
            ]
            cur_t = t_end
    finally:
        proc.terminate()
        try: proc.wait(timeout=3)
        except Exception: proc.kill()
        httpd.shutdown()

    print(f"[{lang.upper()} 4/4] Encoding MP4 ({frame_idx} frames, {cur_t:.1f} s)...", flush=True)
    master_wav = tmp / "master.wav"
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr_out)
        wf.writeframes(np.concatenate(full_audio).tobytes())

    out_script.write_text("\n".join(timeline_md), encoding="utf-8")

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
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    shutil.rmtree(tmp, ignore_errors=True)
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE [{lang.upper()}]: {out_mp4} ({mb:.2f} MB, {cur_t:.1f} s)", flush=True)
    print(f"SCRIPT: {out_script}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    args = ap.parse_args()
    langs = ["ru", "en"] if args.lang == "both" else [args.lang]
    for lg in langs:
        record_lang(lg)


if __name__ == "__main__":
    main()
