from pathlib import Path
import re
source_path = Path('C:/Users/师雨欣/.codex/attachments/9323455d-5201-427e-b458-5fa5a4e6acfc/已粘贴的文本.txt')
src = source_path.read_text(encoding='utf-8')
rep = Path(__file__).with_name('replacement_text_cn.md').read_text(encoding='utf-8')
bykey = {}
for block in rep.split(chr(10)+'## ')[1:]:
    key, body = block.split(chr(10), 1)
    bykey[key.strip()] = body.strip()
keys = ['selection','context','missing','entropy','gbd','selection','noid','country','space','entropy','missing','matrix','repo']
replacements = ['Results and evidence boundaries have been inserted. The permanent external repository link remains to be added after upload.'] + [bykey[k] for k in keys]
needle = chr(38656)+chr(34917)+chr(20805)+chr(47)+chr(26680)+chr(23454)+chr(65306)
positions = []
offset = 0
while True:
    left = src.find('[', offset)
    if left < 0: break
    right = src.find(']', left + 1)
    if right < 0: break
    if needle in src[left:right]:
        begin = left - 1 if left > 0 and src[left - 1] == chr(96) else left
        finish = right + 2 if right + 1 < len(src) and src[right + 1] == chr(96) else right + 1
        positions.append((begin, finish))
    offset = right + 1
if len(positions) != len(replacements): raise RuntimeError(f'found {len(positions)} placeholders, expected {len(replacements)}')
for (left, right), value in reversed(list(zip(positions, replacements))): src = src[:left] + chr(10)+chr(10) + value + src[right:]
out = Path(__file__).with_name('latest_response_filled_cn.md')
out.write_text(src, encoding='utf-8')
print(out)
print('remaining', src.count('['+needle))
