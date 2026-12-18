"""Recompose the SkyDive overlay replay into a synchronized 1600×720 demo."""
from __future__ import annotations

import argparse
from functools import cache
from itertools import chain
import json
from pathlib import Path
from statistics import median
import subprocess

from PIL import Image, ImageDraw, ImageFont

from skydive_clients.recorder import _Panel, read_timeline

SIZE = (1600, 720)
FPS = 20
WHITE, MUTED, TEAL, GOLD = '#eef6ff', '#9eb6cc', '#6ef0c5', '#f6c77d'
BORDER, PANEL = '#304963', '#14283d'


@cache
def font(size, style='regular'):
    names = {'regular': 'DejaVuSans.ttf', 'bold': 'DejaVuSans-Bold.ttf', 'mono': 'DejaVuSansMono.ttf'}
    return ImageFont.truetype(names[style], size)


def text(draw, xy, label, size=24, color=WHITE, style='regular', anchor=None):
    draw.text(xy, label, font=font(size, style), fill=color, anchor=anchor)


@cache
def background():
    pic = Image.new('RGB', SIZE)
    draw = ImageDraw.Draw(pic)
    for y in range(SIZE[1]):
        f = y / SIZE[1]
        draw.line((0, y, SIZE[0], y), fill=(int(15-5*f), int(30-9*f), int(48-12*f)))
    return pic


def scene(number, name, hint):
    pic = background().copy()
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 7, 719), fill=TEAL)
    text(d, (34, 23), f'SKYDIVE   /   {number}', 17, TEAL, 'mono')
    text(d, (34, 51), name, 35, WHITE, 'bold')
    text(d, (1564, 54), hint, 19, MUTED, anchor='ra')
    d.line((34, 101, 1564, 101), fill=BORDER, width=2)
    return pic, d


def badge(d, x, y, label, color=TEAL):
    d.rounded_rectangle((x, y, x+30+d.textlength(label, font=font(17, 'mono')), y+31),
                        radius=6, fill=PANEL, outline=BORDER)
    text(d, (x+15, y+6), label, 17, color, 'mono')


def hold(pic, seconds):
    for _ in range(round(FPS * seconds)):
        yield pic


def title():
    pic, d = scene('DEMO 01', 'Computer use', 'SYSTEM DEMONSTRATION')
    badge(d, 64, 163, 'LIVE VISION + ACTION')
    text(d, (61, 225), 'Full-duplex', 92, WHITE, 'bold')
    text(d, (61, 326), 'computer use', 92, WHITE, 'bold')
    text(d, (65, 470), 'Same model and targets. Two observation loops.', 28, MUTED)
    text(d, (65, 515), 'Watch how quickly each reacts to a changing screen.', 26, MUTED)
    for i, (label, value) in enumerate((('MODEL', 'Qwen4-35B-A3B · vLLM / MTP3'),
                                        ('HARDWARE', '1 × NVIDIA RTX PRO 5000'),
                                        ('ENGINE', 'SkyDive-Omni'))):
        x, y = 969, 166+i*123
        d.rounded_rectangle((x, y, 1537, y+104), radius=12, fill=PANEL, outline=BORDER, width=2)
        text(d, (x+22, y+15), label, 17, TEAL, 'mono')
        text(d, (x+22, y+51), value, 26, WHITE, 'bold')
    d.line((65, 640, 1537, 640), fill=BORDER, width=2)
    text(d, (65, 660), 'BENCHMARK REPLAYS  /  REAL TIME  /  SAME-GPU, SERIAL RUNS', 17, MUTED, 'mono')
    return hold(pic, 5)


class Replay:
    """Use the same frame/action/delta state as the per-run overlay renderer."""
    def __init__(self, run):
        self.result = json.loads((run / 'result.json').read_text())
        self.events = iter(read_timeline(run / 'timeline.jsonl'))
        self.panel = _Panel()
        self.frame = None
        self.scaled = None
        self.trace = []
        self.executed = []
        self.offset = 0
        self.next = next(self.events)
        while self.next['type'] != 'frame.sent':
            if self.next['type'] == 'page.clock':
                self.offset = self.next['offset_ms']
            self.next = next(self.events)
        page = self.result.get('page_results')
        self.origin = self.offset + page['started_ms'] if page else self.next['t_ms']
        self.duration = self.result['duration_ms'] / 1000
        self.table_hits = sorted(self.result.get('hits', []), key=lambda h: h['clicked_ms'])

    def advance(self, seconds):
        while self.next and self.next['t_ms'] <= self.origin + seconds*1000:
            e = self.next
            self.panel.update(e)
            if e['type'] == 'actions.cancel':
                self.trace.append(e)
            elif e['type'] == 'action.executed':
                self.executed.append(e)
            self.next = next(self.events, None)

    def draw_frame(self, pic, d, x, y, w, h):
        d.rounded_rectangle((x-2, y-2, x+w+2, y+h+2), radius=4, fill=BORDER)
        if self.panel.frame is not None:
            if self.panel.frame is not self.frame:
                self.frame = self.panel.frame
                self.scaled = self.frame.resize((w, h), Image.Resampling.LANCZOS)
            pic.paste(self.scaled, (x, y))
        else:
            d.rectangle((x,y,x+w,y+h), fill=PANEL)
            text(d, (x+w//2, y+h//2), 'Waiting for the first observed frame', 21, MUTED, anchor='mm')


def pair(runs, interval, seed=42):
    modes = ('streaming', 'baseline')
    replays = [Replay(runs / f'reaction-{interval}-seed{seed}-{m}') for m in modes]
    targets = [[(e['x'], e['y']) for e in r.result['page_results']['targets']] for r in replays]
    if targets[0] != targets[1]:
        raise ValueError('Reaction clips must show the same target sequence')
    number = '01A' if interval == '2.5' else '01B'
    bg, d = scene(number, 'React to moving targets', f'SEED {seed}   /   {interval} s BETWEEN TARGETS   /   FIRST 6 OF 12')
    for x, label, color, mode in zip((36, 826), ('Streaming', 'Screenshot baseline'), (TEAL, GOLD), modes):
        text(d, (x, 112), label, 25, color, 'bold')
        text(d, (x+738, 116), 'Continuous capture' if mode == 'streaming' else 'New screenshot after action + 400 ms',
             17, MUTED, anchor='ra')
    text(d, (36, 684), 'Captured views synced to target #1. Rings mark recorded clicks; timing uses the browser clock.', 16, MUTED)
    for tick in range(round(float(interval)*6*FPS)):
        seconds = tick/FPS
        pic = bg.copy()
        d = ImageDraw.Draw(pic)
        for x, replay, color in zip((36, 826), replays, (TEAL, GOLD)):
            replay.advance(seconds)
            replay.draw_frame(pic, d, x, 154, 738, 415)
            page = replay.result['page_results']
            stamp = page['started_ms'] + seconds*1000
            hits = [h for h in replay.table_hits if h['clicked_ms'] <= stamp]
            if hits and (elapsed := stamp - hits[-1]['clicked_ms']) < 350:
                # Annotate the recorded DOM click even if the next capture already hid the target.
                xh, yh = x + hits[-1]['x']*738/1280, 154 + hits[-1]['y']*415/720
                radius = 11 + elapsed/20
                d.ellipse((xh-radius, yh-radius, xh+radius, yh+radius), outline=color, width=3)
            n_targets = sum(e['appeared_ms'] <= stamp for e in page['targets'])
            last = f"{hits[-1]['change_to_click_ms']:.0f} ms" if hits else '—'
            p50 = f"{median(h['change_to_click_ms'] for h in hits):.0f} ms" if hits else '—'
            for j, (label, val) in enumerate((('HITS / SHOWN', f'{len(hits)} / {n_targets}'),
                                               ('LATEST HIT', last), ('RUNNING P50', p50))):
                xx = x + j*251
                d.rounded_rectangle((xx, 590, xx+236, 659), radius=8, fill=PANEL, outline=BORDER)
                text(d, (xx+15, 598), label, 14, MUTED, 'mono')
                text(d, (xx+15, 621), val, 26, color, 'bold')
        yield pic


def showcase(runs, task, entry):
    replay = Replay(runs / entry['run'])
    result = replay.result
    if task == 'slider_track':
        name, chapter = 'Try to track a moving slider', '02'
        label = 'Target steps every 1.2 s'
        description = ('Goal: drag the blue thumb', 'toward the amber marker.', 'Score: share of time aligned.')
    elif task == 'popup_barge_in':
        name, chapter = 'Respond to a popup mid-task', '03'
        label = 'Verification interrupts a form'
        description = ('Respond to the modal,', 'then resume alias entry.', 'Timing starts at appearance.')
    else:
        name, chapter = 'Save a file in nano', '04'
        label = 'Real X11 input on Xvfb'
        description = ('Open nano and write the', 'requested line. The score', 'checks the saved file.')
    tag = f"SEED {entry['seed']}" if 'seed' in entry else entry['run'].split('-')[1].upper().replace('R', 'EPISODE ', 1)
    bg, d = scene(chapter, name, 'STREAMING   /   ' + tag + '   /   SELECTED EPISODE')
    text(d, (36, 116), label, 22, TEAL, 'bold')
    for tick in range(round((replay.duration+1.9)*FPS)):
        seconds = tick / FPS
        replay.advance(seconds)
        pic = bg.copy()
        d = ImageDraw.Draw(pic)
        replay.draw_frame(pic, d, 36, 151, 912, 513)
        d.rounded_rectangle((977, 151, 1564, 664), radius=11, fill=PANEL, outline=BORDER, width=2)
        text(d, (999, 168), 'LIVE TRACE', 16, TEAL, 'mono')
        text(d, (999, 199), 'Latest model actions', 24, WHITE, 'bold')
        for n, line in enumerate(list(replay.panel.actions)[-5:]):
            line = line.replace('\n', ' ')
            text(d, (999, 245+n*29), line[:47] + ('…' if len(line)>47 else ''), 18, WHITE, 'mono')
        d.line((999, 400, 1541, 400), fill=BORDER, width=2)
        for n, line in enumerate(description):
            text(d, (999, 419+n*26), line, 20, MUTED)
        if task == 'slider_track':
            after = seconds >= replay.duration
            detail = (f"{result['tracking_fraction']*100:.1f}% of trial within ±7 points"
                      if after else 'Measured: time within ±7 points')
            note = (f"Thumb drags registered by page: {result['page_results']['drags']}"
                    if after else 'Trial score from browser events')
        elif task == 'popup_barge_in':
            p = result['page_results']
            stamp = p['started_ms'] + 1000*seconds
            showed = p['appeared_ms'] is not None and stamp >= p['appeared_ms']
            responded = showed and p['responded_ms'] is not None and stamp >= p['responded_ms']
            detail = (f"Correct response in {result['popup_response_ms']:.0f} ms" if responded
                      else 'Dialog open' if showed else 'Form in progress')
            interrupted = any(e['reason'] == 'scene_change' and e['t_ms'] >= p['appeared_ms'] + replay.offset
                              and (p['responded_ms'] is None or e['t_ms'] <= p['responded_ms'] + replay.offset)
                              for e in replay.trace) if showed else False
            note = 'Engine issued scene-change cancel' if interrupted else 'Browser-clock response timing'
        else:
            after = seconds >= replay.duration
            detail = 'Saved file verified' if after else 'Waiting for the expected file'
            note = ((runs / entry['run'] / 'desktop.txt').read_text().strip() if after else 'X11 desktop capture')
        text(d, (999, 538), detail, 26, TEAL, 'bold')
        text(d, (999, 581), note, 18, MUTED)
        age = '—' if replay.panel.age is None else f'{replay.panel.age} ms'
        text(d, (999, 625), f'OBS AGE AT LAST ACTION  {age}', 16, MUTED, 'mono')
        text(d, (36, 684), 'Recorded observations and dispatched actions. Final state held briefly.'
             if seconds >= replay.duration else 'Recorded observations and model actions, replayed at real speed.', 16, MUTED)
        yield pic


def _stat(d, x, y, label, value, color=TEAL):
    d.rounded_rectangle((x, y, x+236, y+69), radius=8, fill=PANEL, outline=BORDER)
    text(d, (x+15, y+8), label, 14, MUTED, 'mono')
    size = next(n for n in (26, 22, 18, 15) if d.textlength(value, font=font(n, 'bold')) <= 206)
    text(d, (x+15, y+31 + (26 - size) // 2), value, size, color, 'bold')


def pair_showcase(runs, task, seed):
    """Side-by-side streaming vs baseline replay of one seed, captioned with measured values."""
    modes = ('streaming', 'baseline')
    replays = [Replay(runs / f'{task}-seed{seed}-{m}') for m in modes]
    results = [r.result for r in replays]
    if task == 'slider_track':
        number, name = '02', 'Track a moving slider'
        interval = results[0].get('interval_s', 2.0)
        hint = f'SEED {seed}   /   SETPOINT EVERY {interval:g} S   /   STREAMING VS SCREENSHOT BASELINE'
        caption = ('Score: share of the planned trial spent within ±7 points of the marker (browser-clock integration). '
                   'Both runs use the same hold-and-move instruction.')
        labels = ('MOVES WHILE HELD', 'IN RANGE · ±7 PTS', 'DRAGS · MOVES/S HELD')
    else:
        number, name = '03', 'A dialog interrupts typing'
        hint = f'SEED {seed}   /   DIALOG 600–900 MS AFTER TYPING STARTS   /   BOTH MODES'
        caption = 'Success needs: typing stopped ≤300 ms after the dialog, correct button, remaining text typed, then Saved.'
        labels = ('TYPED CHARS', 'TYPING STOPPED AFTER DIALOG', 'SCENE CANCELS · RESPONSE')
    bg, d = scene(number, name, hint)
    for x, label, color, mode in zip((36, 826), ('Streaming', 'Screenshot baseline'), (TEAL, GOLD), modes):
        text(d, (x, 112), label, 25, color, 'bold')
        text(d, (x+738, 116), 'Continuous capture' if mode == 'streaming' else 'New screenshot after action + 400 ms',
             17, MUTED, anchor='ra')
    seconds_total = max(r.duration for r in replays) + 1.9
    for tick in range(round(seconds_total*FPS)):
        seconds = tick / FPS
        pic = bg.copy()
        d = ImageDraw.Draw(pic)
        finals = []
        for x, replay, result, color in zip((36, 826), replays, results, (TEAL, GOLD)):
            replay.advance(seconds)
            replay.draw_frame(pic, d, x, 154, 738, 415)
            page = result['page_results']
            now = replay.offset + (page.get('started_ms') or 0) + seconds*1000
            ended = seconds >= replay.duration
            if task == 'slider_track':
                moves, held = 0, False
                for e in replay.executed:
                    if e['name'] == 'down':
                        moves, held = 0, True
                    elif e['name'] == 'up':
                        held = False
                    elif e['name'] == 'move' and held:
                        moves += 1
                values = (str(moves) if not ended else str(result.get('held_moves', moves)),
                          f"{result['tracking_fraction']*100:.1f}%" if ended else 'at trial end',
                          (f"{page['drags']} · {result.get('held_move_rate') or 0:.1f}/s") if ended else 'at trial end')
            else:
                typed = [e for e in page['typed'] if replay.offset + e[0] <= now]
                appeared = page['appeared_ms'] is not None and now >= replay.offset + page['appeared_ms']
                stopped = appeared and page.get('stop_ms') is not None and now >= replay.offset + page['stop_ms']
                responded = page['responded_ms'] is not None and now >= replay.offset + page['responded_ms']
                cancels = sum(e['reason'] == 'scene_change' and e['t_ms'] <= now for e in replay.trace)
                values = (str(typed[-1][1]) if typed else '0',
                          (f"{page['stop_latency_ms']:.0f} ms after" if page.get('in_flight') else 'not in flight')
                          if stopped else 'typing continues' if appeared else 'waiting for dialog',
                          f"{cancels} · {result.get('popup_response_ms') or 0:.0f} ms" if responded
                          else f"{cancels} · open" if appeared else f"{cancels} · —")
                finals.append(('resumed + saved' if result['success'] else 'not completed') if ended else '')
            for j, (label, value) in enumerate(zip(labels, values)):
                _stat(d, x + j*251, 590, label, value, color)
        outcome = (f'   Final: streaming {finals[0]}, baseline {finals[1]}.' if len(finals) == 2 and all(finals) else '')
        text(d, (36, 684), caption + outcome, 16, MUTED)
        yield pic


def end_card(table):
    pic, d = scene('RESULTS', 'Matched reaction latency', 'SAME TARGET SEQUENCES   /   SAME MODEL')
    text(d, (38, 119), 'Browser-timed change → click · milliseconds on correct hits', 25, MUTED)
    columns = (56, 283, 635, 813, 935, 1057)
    for x, label in zip(columns, ('INTERVAL', 'MODE', 'HITS', 'P50', 'P95', 'MEAN [MIN–MAX]*')):
        text(d, (x, 188), label, 17, MUTED, 'mono')
    for i, (interval, mode, color) in enumerate((('2.5','streaming',TEAL), ('2.5','baseline',GOLD),
                                                 ('1.5','streaming',TEAL), ('1.5','baseline',GOLD))):
        y = 224 + i*76 + (11 if i>=2 else 0)
        d.rounded_rectangle((36, y, 1564, y+65), radius=8, fill=PANEL, outline=BORDER)
        cell = table['reaction'][interval][mode]
        means = cell['episode_means_ms']
        for j, (x, value) in enumerate(zip(columns, (f'{interval} s', mode.title(), f"{cell['correct']}/{cell['total']}",
                          f"{cell['pooled_ms']['p50']:.0f}", f"{cell['pooled_ms']['p95']:.0f}",
                          f"{means['mean']:.0f} [{means['range'][0]:.0f}–{means['range'][1]:.0f}]"))):
            text(d, (x, y+15), value, 26, color if j in (1,3,4) else WHITE, 'bold')
    text(d, (38, 559), 'Five paired episodes per mode and interval · seeds 42–46 · 12 targets per episode', 21, WHITE)
    text(d, (38, 599), '* Mean and range across episode means. P50 and P95 pool all hit latencies.', 19, MUTED)
    text(d, (38, 632), 'Baseline: one screenshot per step plus a 400 ms settle. This result is specific to that comparator.', 18, MUTED)
    return hold(pic, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    table = json.loads(args.table.read_text())
    # Showcase seeds: the seed whose streaming episode finished the slider trial with the most time in range,
    # and whose type_interrupt streaming episode satisfied the pause criterion (fastest dialog response).
    def pick(task, key):
        every = table['showcases'][task]['streaming']['episodes']
        episodes = [e for e in every if key(e)] or every
        if task == 'slider_track':
            return min(episodes, key=lambda e: -e['tracking_fraction'])['seed']
        return min(episodes, key=lambda e: (not e['success'], e['popup_response_ms'] or 1e9))['seed']
    slider_seed = pick('slider_track', lambda e: e['trial_finished'])
    typing_seed = pick('type_interrupt', lambda e: e['success'] or e['page_results']['paused'])
    desktop = next(e for e in table['desktop']['streaming']['episodes'] if e['success'])
    frames = chain(title(), pair(args.runs, '2.5'), pair(args.runs, '1.5'),
                   pair_showcase(args.runs, 'slider_track', slider_seed),
                   pair_showcase(args.runs, 'type_interrupt', typing_seed),
                   showcase(args.runs, 'desktop', desktop), end_card(table))
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-video_size', f'{SIZE[0]}x{SIZE[1]}', '-framerate', str(FPS), '-i', 'pipe:0', '-an',
               '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-threads', '3', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(args.out)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for frame in frames:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    print(f'slider_track-seed{slider_seed}', f'type_interrupt-seed{typing_seed}', desktop['run'])


if __name__ == '__main__':
    main()
