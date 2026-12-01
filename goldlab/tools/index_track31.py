"""Индексатор журнала track31-doc.md (P1А): строит docs/журнал/INDEX-track31.md по всем параграфам."""
import collections
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC = os.path.join(ROOT, 'docs', 'журнал', 'track31-doc.md')
OUT = os.path.join(ROOT, 'docs', 'журнал', 'INDEX-track31.md')

THEMES = [
    ('1. Ядро, 4D-геометрия, Лоренц, итератор',
     r'ядр|лоренц|буст|итератор|размерност|сло[йяи]|фазон|децимац|окно|конус|порядок|упорядоч'),
    ('2. Тонкий мир, 3 поколения, SO(10)/PS, биты',
     r'тонк|поколен|5917|семейств|спинор|бивектор|бит|пати|салам|so\(10\)|лептонн|орбит|обод|шур'),
    ('3. Массы фермионов, нейтрино, CKM/PMNS',
     r'масс|лестниц|зерн|кварк|нейтрин|качел|ckm|pmns|смешиван|юкав|текстур|спектр'),
    ('4. Калибровочные связи, Хиггс, КХД, протон',
     r'связ|бег|хиггс|бозон|λ\(|кхд|цвет|струн|трубк|конфайнмент|протон|α_s|ρ\*|порог|дельта|янг|миллс|\bym\b|мезон|барион'),
    ('5. Динамика, движок, пропагатор, пары, поле',
     r'движ|марш|пропагатор|exchange|поток|пол[ея]|кулон|юкав|пар[ыа]|рассеян|щел|интерфер|дирак|слаб|v−a|распад|w/z|коллайдер|студи'),
    ('6. Атомы (H, He, H2, Li), кванты, Белл',
     r'атом|водород|гели|лити|молекул|h₂|\bh2\b|резольвент|нейман|fci|такер|белл|синглет|хом|наблюдател|rg-мост|13\.5'),
    ('7. Гравитация, ОТО, ЧД, гравиволны, космология, Λ, DM',
     r'гравит|тяготен|шварцшильд|кеплер|шапиро|час[ыо]|звезд|дыр|хокинг|волн|квадрупол|космол|инфляц|радион|тёмн|темн|боголюбов|лептогенез|соркин|кошк|dustball|фридман|ситтер|\bλ\b|больш.*взрыв'),
]


def main():
    with open(SRC, encoding='utf-8') as f:
        lines = f.readlines()

    entries = []
    cur = None
    for idx, line in enumerate(lines, 1):
        m = re.match(r'^##\s+(?:§)?(\d+[а-яa-z]?)\.\s*(.+)$', line.strip())
        if m:
            if cur:
                entries.append(cur)
            cur = {'sec': m.group(1), 'line': idx, 'title': m.group(2).strip(), 'body': []}
        elif cur is not None and len(cur['body']) < 25:
            cur['body'].append(line)
    if cur:
        entries.append(cur)

    def classify(e):
        txt = (e['title'] + ' ' + ''.join(e['body'][:12])).lower()
        scores = [(len(re.findall(pat, txt)), name) for name, pat in THEMES]
        scores.sort(reverse=True)
        return scores[0][1] if scores[0][0] > 0 else '0. Прочее / инфраструктура'

    def status_of(title):
        st = ''.join(sym for sym in ('✓', '◐', '✗', '↺') if sym in title)
        return st or '·'

    by_theme = collections.defaultdict(list)
    st_cnt = collections.Counter()
    for e in entries:
        e['theme'] = classify(e)
        e['st'] = status_of(e['title'])
        for ch in e['st']:
            st_cnt[ch] += 1
        by_theme[e['theme']].append(e)

    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(f'# Индекс журнала `track31-doc.md` ({len(entries)} параграфов, {len(lines)} строк)\n\n')
        f.write('> Сгенерировано `goldlab/tools/index_track31.py` (P1А). Статусы: `✓` закрыто/подтверждено, `◐` частично, `✗` тупик/опровергнуто, `↺` отменено/заменено позднее.\n\n')
        f.write('## Статистика по темам\n\n| Тема | Параграфов | ✓ | ◐ | ✗ | ↺ |\n|---|---:|---:|---:|---:|---:|\n')
        for th in sorted(by_theme):
            lst = by_theme[th]
            c_ok = sum('✓' in x['st'] for x in lst)
            c_half = sum('◐' in x['st'] for x in lst)
            c_no = sum('✗' in x['st'] for x in lst)
            c_rev = sum('↺' in x['st'] for x in lst)
            f.write(f'| {th} | {len(lst)} | {c_ok} | {c_half} | {c_no} | {c_rev} |\n')

        f.write('\n## Отмеченные тупики и отмены (`✗` / `↺`)\n\n')
        for e in entries:
            if '✗' in e['st'] or '↺' in e['st']:
                f.write(f"- **§{e['sec']}** (L{e['line']}) [{e['st']}] {e['title'][:170]}\n")

        f.write('\n## Полное оглавление по темам\n')
        for th in sorted(by_theme):
            f.write(f'\n### {th} ({len(by_theme[th])})\n\n')
            for e in by_theme[th]:
                f.write(f"- **§{e['sec']}** (L{e['line']}) [{e['st']}] {e['title'][:160]}\n")

    print(f'Indexed {len(entries)} sections ({len(lines)} lines) -> {OUT}')
    print('Statuses:', dict(st_cnt))
    for th in sorted(by_theme):
        print(f'  {th}: {len(by_theme[th])}')


if __name__ == '__main__':
    main()
