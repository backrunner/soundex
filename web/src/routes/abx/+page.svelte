<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import { RootLayout } from 'svedocs/theme';
  import loadSearch from 'virtual:svedocs/search-loader';
  import themeComponents from 'virtual:svedocs/theme-components';
  import type {
    AbxSessionDraft,
    AbxSubmitResponse,
    AbxUnblindedReport,
    BlindPackSummary,
    BlindTrialSummary,
    TrialAnswer
  } from '#lib/types.js';

  let { data } = $props();

  type StimulusKey = 'A' | 'B' | 'X' | 'R';

  let packs = $state<BlindPackSummary[]>([]);
  let pack = $state<BlindPackSummary | null>(null);
  let currentIndex = $state(0);
  let listener = $state('');
  let equipment = $state('');
  let answers = $state<Record<string, TrialAnswer>>({});

  let loadingPack = $state(true);
  let loadingAudio = $state(false);
  let savingDraft = $state(false);
  let submitting = $state(false);
  let statusNotice = $state('');
  let errorMsg = $state('');

  let playing = $state(false);
  let activeStim = $state<StimulusKey>('A');
  let durationSec = $state(10);
  let loopStart = $state(0);
  let loopEnd = $state(10);
  let playPos = $state(0);

  let reportResult = $state<AbxSubmitResponse | null>(null);
  let unblindDialog = $state<HTMLDialogElement | null>(null);

  let audioCtx: AudioContext | null = null;
  const trialBufferCache = new Map<string, Partial<Record<StimulusKey, AudioBuffer>>>();
  let gainNodes: Partial<Record<StimulusKey, GainNode>> = {};
  let srcNodes: AudioBufferSourceNode[] = [];
  let startWallTime = 0;
  let playTimerId = 0;
  let saveTimerId = 0;

  const currentTrial = $derived<BlindTrialSummary | null>(
    pack && pack.trials[currentIndex] ? pack.trials[currentIndex] : null
  );

  const currentAnswer = $derived<TrialAnswer>(
    currentTrial
      ? (answers[currentTrial.id] ?? { answer: null, confidence: null, notes: '' })
      : { answer: null, confidence: null, notes: '' }
  );

  const answeredCount = $derived(
    pack
      ? pack.trials.filter((t) => {
          const a = answers[t.id]?.answer;
          return a === 'A' || a === 'B';
        }).length
      : 0
  );

  const allAnswered = $derived(Boolean(pack && pack.trial_count > 0 && answeredCount === pack.trial_count));

  function ensureEqualPowerCurve(fadeOut: boolean): Float32Array {
    const steps = 32;
    const curve = new Float32Array(steps);
    for (let i = 0; i < steps; i++) {
      const t = i / (steps - 1);
      curve[i] = fadeOut ? Math.cos(t * Math.PI * 0.5) : Math.sin(t * Math.PI * 0.5);
    }
    return curve;
  }
  const fadeInCurve = ensureEqualPowerCurve(false);
  const fadeOutCurve = ensureEqualPowerCurve(true);

  onMount(async () => {
    try {
      const res = await fetch('/api/abx/packs');
      if (!res.ok) throw new Error('Unable to fetch blind ABX packs');
      const list = (await res.json()) as BlindPackSummary[];
      packs = list;
      if (list.length > 0) {
        const preferred = list.find((p) => p.id.includes('p123')) ?? list[0];
        await selectPack(preferred);
      } else {
        statusNotice = 'No blind ABX listening pack found under data/runs/abx-*.';
      }
    } catch {
      errorMsg = 'Cannot reach /api/abx/packs. Start soundex-server via `make dev`.';
    } finally {
      loadingPack = false;
    }
  });

  async function selectPack(chosen: BlindPackSummary) {
    stopAudio();
    pack = chosen;
    currentIndex = 0;
    reportResult = null;
    answers = {};

    // Restore server draft + merge newer localStorage draft if present
    let draft: AbxSessionDraft | null = null;
    try {
      const res = await fetch(`/api/abx/packs/${chosen.id}/session`);
      if (res.ok) draft = (await res.json()) as AbxSessionDraft;
    } catch {
      // Fallback to localStorage below
    }

    try {
      const localRaw = localStorage.getItem(`soundex-abx-draft-${chosen.id}`);
      if (localRaw) {
        const localDraft = JSON.parse(localRaw) as AbxSessionDraft;
        const localCount = Object.values(localDraft.answers || {}).filter(
          (a) => a.answer === 'A' || a.answer === 'B'
        ).length;
        const serverCount = Object.values(draft?.answers || {}).filter(
          (a) => a.answer === 'A' || a.answer === 'B'
        ).length;
        if (!draft || localCount >= serverCount) {
          draft = localDraft;
        }
      }
    } catch {
      // Ignore corrupt localStorage
    }

    if (draft) {
      listener = draft.listener || '';
      equipment = draft.equipment || '';
      currentIndex = Math.max(0, Math.min(chosen.trials.length - 1, draft.current_index || 0));
      answers = draft.answers || {};
    }

    if (chosen.trials[currentIndex]) {
      await loadTrialAudio(chosen.trials[currentIndex]);
    }
  }

  function scheduleDraftSave() {
    if (!pack) return;
    const snapshot: AbxSessionDraft = {
      protocol: pack.protocol,
      updated_at: new Date().toISOString(),
      listener,
      equipment,
      current_index: currentIndex,
      answers
    };
    try {
      localStorage.setItem(`soundex-abx-draft-${pack.id}`, JSON.stringify(snapshot));
    } catch {
      // Ignore storage quota errors
    }

    if (saveTimerId) clearTimeout(saveTimerId);
    const activePackId = pack.id;
    saveTimerId = window.setTimeout(async () => {
      savingDraft = true;
      try {
        await fetch(`/api/abx/packs/${activePackId}/session`, {
          method: 'PUT',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(snapshot)
        });
      } catch {
        // Ignore offline save retry
      } finally {
        savingDraft = false;
      }
    }, 350);
  }

  async function ensureTrialDecoded(
    packId: string,
    trial: BlindTrialSummary
  ): Promise<Partial<Record<StimulusKey, AudioBuffer>>> {
    const key = `${packId}:${trial.id}`;
    const existing = trialBufferCache.get(key);
    if (existing) return existing;

    if (!audioCtx) audioCtx = new AudioContext();
    const out: Partial<Record<StimulusKey, AudioBuffer>> = {};
    await Promise.all(
      trial.stimuli.map(async (stim) => {
        const res = await fetch(`/api/abx/packs/${packId}/audio/${trial.id}/${stim}.wav`);
        if (!res.ok) throw new Error(`Failed loading ${trial.id}/${stim}.wav`);
        const arr = await res.arrayBuffer();
        out[stim] = await audioCtx!.decodeAudioData(arr);
      })
    );
    if (trialBufferCache.size >= 8) {
      const oldest = trialBufferCache.keys().next().value;
      if (oldest) trialBufferCache.delete(oldest);
    }
    trialBufferCache.set(key, out);
    return out;
  }

  async function loadTrialAudio(trial: BlindTrialSummary) {
    if (!pack) return;
    stopAudio();
    loadingAudio = true;
    errorMsg = '';
    activeStim = 'A';

    try {
      const buffers = await ensureTrialDecoded(pack.id, trial);
      const refBuf = buffers.A;
      durationSec = refBuf ? refBuf.duration : 10;
      loopStart = 0;
      loopEnd = Number(durationSec.toFixed(2));
      playPos = 0;

      // Background preload next trial silently
      const nextTrial = pack.trials[currentIndex + 1];
      if (nextTrial) {
        void ensureTrialDecoded(pack.id, nextTrial).catch(() => {});
      }
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    } finally {
      loadingAudio = false;
    }
  }

  async function goToTrial(idx: number) {
    if (!pack || idx < 0 || idx >= pack.trials.length) return;
    currentIndex = idx;
    scheduleDraftSave();
    await loadTrialAudio(pack.trials[idx]);
  }

  async function startAudio() {
    if (!pack || !currentTrial) return;
    if (!audioCtx) audioCtx = new AudioContext();
    if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
    }
    const buffers = await ensureTrialDecoded(pack.id, currentTrial);
    teardownPlayback();

    const start = Math.max(0, Math.min(loopStart, durationSec - 0.25));
    const end = Math.max(start + 0.25, Math.min(loopEnd, durationSec));
    const span = end - start;
    const offset = start + ((Math.max(playPos, start) - start) % span);
    const t0 = audioCtx.currentTime + 0.02;

    const newGains: Partial<Record<StimulusKey, GainNode>> = {};
    const newSources: AudioBufferSourceNode[] = [];

    for (const stim of currentTrial.stimuli) {
      const buf = buffers[stim];
      if (!buf) continue;
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.loopStart = start;
      src.loopEnd = end;
      const g = audioCtx.createGain();
      g.gain.setValueAtTime(stim === activeStim ? 1 : 0, t0);
      src.connect(g);
      g.connect(audioCtx.destination);
      src.start(t0, offset);
      newSources.push(src);
      newGains[stim] = g;
    }

    gainNodes = newGains;
    srcNodes = newSources;
    startWallTime = t0 - (offset - start);
    playing = true;
    playTimerId = window.setInterval(() => {
      if (!audioCtx || !playing) return;
      const elapsed = Math.max(0, audioCtx.currentTime - startWallTime);
      playPos = start + (elapsed % span);
    }, 50);
  }

  function stopAudio() {
    if (audioCtx && playing) {
      const span = Math.max(0.25, loopEnd - loopStart);
      playPos = loopStart + (Math.max(0, audioCtx.currentTime - startWallTime) % span);
    }
    teardownPlayback();
    playing = false;
  }

  function teardownPlayback() {
    if (playTimerId) {
      clearInterval(playTimerId);
      playTimerId = 0;
    }
    for (const s of srcNodes) {
      try {
        s.stop();
        s.disconnect();
      } catch {
        // Ignore already stopped sources
      }
    }
    Object.values(gainNodes).forEach((g) => g?.disconnect());
    srcNodes = [];
    gainNodes = {};
  }

  function switchStimulus(stim: StimulusKey) {
    if (!currentTrial || !currentTrial.stimuli.includes(stim)) return;
    if (stim === activeStim) {
      if (!playing) void startAudio();
      return;
    }
    const prev = activeStim;
    activeStim = stim;
    if (!playing) {
      void startAudio();
      return;
    }
    if (!audioCtx) return;
    const now = audioCtx.currentTime;
    const gPrev = gainNodes[prev];
    const gNext = gainNodes[stim];
    if (gPrev) {
      gPrev.gain.cancelScheduledValues(now);
      gPrev.gain.setValueCurveAtTime(fadeOutCurve, now, 0.008);
    }
    if (gNext) {
      gNext.gain.cancelScheduledValues(now);
      gNext.gain.setValueCurveAtTime(fadeInCurve, now, 0.008);
    }
  }

  function updateAnswer(patch: Partial<TrialAnswer>) {
    if (!currentTrial) return;
    const prev = answers[currentTrial.id] ?? { answer: null, confidence: null, notes: '' };
    answers = {
      ...answers,
      [currentTrial.id]: { ...prev, ...patch }
    };
    scheduleDraftSave();
  }

  function exportJson() {
    if (!pack) return;
    const payload = {
      protocol: pack.protocol,
      created_at: new Date().toISOString(),
      listener: listener.trim(),
      equipment: equipment.trim(),
      answers
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${pack.id}-responses.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function openUnblindDialog() {
    if (!allAnswered || !unblindDialog) return;
    unblindDialog.showModal();
  }

  async function handleDialogClose() {
    if (!unblindDialog) return;
    const decision = unblindDialog.returnValue;
    unblindDialog.returnValue = '';
    if (decision === 'confirm') {
      await submitAndUnblind();
    }
  }

  async function submitAndUnblind() {
    if (!pack || !allAnswered) return;
    submitting = true;
    errorMsg = '';
    try {
      const res = await fetch(`/api/abx/packs/${pack.id}/submit`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          listener,
          equipment,
          answers,
          reveal_report: true
        })
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error || 'Submission failed');
      reportResult = body as AbxSubmitResponse;
      statusNotice = `Responses saved cleanly to ${reportResult.saved_file}.`;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    } finally {
      submitting = false;
    }
  }

  function handleKeydown(ev: KeyboardEvent) {
    const tag = ev.target instanceof HTMLElement ? ev.target.tagName : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (!currentTrial) return;

    if (ev.key === '1') {
      switchStimulus('A');
    } else if (ev.key === '2') {
      switchStimulus('B');
    } else if (ev.key === '3') {
      switchStimulus(currentTrial.kind === 'abx' ? 'X' : 'R');
    } else if (ev.code === 'Space') {
      ev.preventDefault();
      if (playing) stopAudio();
      else void startAudio();
    } else if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      void goToTrial(currentIndex - 1);
    } else if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      void goToTrial(currentIndex + 1);
    }
  }

  function formatPct(stat: { hits: number; total: number; rate: number }): string {
    return `${stat.hits}/${stat.total} (${(stat.rate * 100).toFixed(1)}%)`;
  }

  onDestroy(() => {
    if (saveTimerId) clearTimeout(saveTimerId);
    stopAudio();
    if (audioCtx) void audioCtx.close();
  });
</script>

<svelte:window onkeydown={handleKeydown} />

<RootLayout
  config={data.config}
  pages={data.pages}
  tree={data.tree}
  {loadSearch}
  {themeComponents}
  headTitle="Blind ABX Studio — P123 Listening Evaluation"
  headDescription="Conduct strictly blinded ABX and Closer-to-Reference audio comparisons."
  mobileCurrentPath="/abx"
>
  <main id="content" class="sx-shell">
    <header class="flex flex-wrap items-end justify-between gap-4">
      <div>
        <p class="text-xs font-semibold uppercase tracking-widest text-[var(--sx-accent)]">
          Strict Double-Blind Protocol · soundex-p123-abx-v1
        </p>
        <h1 class="text-2xl font-bold tracking-tight sm:text-3xl">Blind ABX Studio</h1>
        <p class="mt-1 max-w-2xl text-sm text-[var(--sx-muted)]">
          Zero spectra, waveforms, or system labels are fetched prior to completion. Switch seamlessly
          with 8 ms equal-power crossfades; draft ratings persist locally and on disk.
        </p>
      </div>
      <a class="sx-btn" href="/workbench">← Back to Audio Lab</a>
    </header>

    {#if errorMsg}
      <div class="sx-card border-[var(--sx-danger)] text-sm text-[var(--sx-danger)]" role="alert">
        {errorMsg}
      </div>
    {/if}

    {#if loadingPack}
      <div class="sx-card grid gap-2">
        <span class="text-sm text-[var(--sx-muted)]">Scanning blinded listening packs…</span>
        <progress class="sx-progress" aria-label="Loading ABX packs"></progress>
      </div>
    {:else if pack}
      <!-- Session Metadata & Progress -->
      <section class="sx-card grid gap-3" aria-label="Session Progress and Metadata">
        <div class="grid gap-3 md:grid-cols-3">
          <div>
            <label for="abx-pack-select" class="mb-1 block text-xs font-semibold text-[var(--sx-muted)]">
              Listening Pack
            </label>
            <select
              id="abx-pack-select"
              class="w-full rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-2 text-sm"
              value={pack.id}
              onchange={(e) => {
                const chosen = packs.find((p) => p.id === (e.currentTarget as HTMLSelectElement).value);
                if (chosen) void selectPack(chosen);
              }}
            >
              {#each packs as p}
                <option value={p.id}>{p.id} ({p.trial_count} trials)</option>
              {/each}
            </select>
          </div>
          <div>
            <label for="abx-listener" class="mb-1 block text-xs font-semibold text-[var(--sx-muted)]">
              Listener ID / Name
            </label>
            <input
              id="abx-listener"
              type="text"
              placeholder="e.g. Listener-01"
              bind:value={listener}
              oninput={scheduleDraftSave}
              class="w-full rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-2 text-sm"
            />
          </div>
          <div>
            <label for="abx-equipment" class="mb-1 block text-xs font-semibold text-[var(--sx-muted)]">
              Headphones / DAC / Volume Note
            </label>
            <input
              id="abx-equipment"
              type="text"
              placeholder="e.g. Sennheiser HD650, RME ADI-2"
              bind:value={equipment}
              oninput={scheduleDraftSave}
              class="w-full rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-2 text-sm"
            />
          </div>
        </div>

        <div class="grid gap-1.5">
          <div class="flex flex-wrap items-center justify-between text-xs text-[var(--sx-muted)]">
            <span role="status" aria-live="polite">
              Progress: <strong>{answeredCount} / {pack.trial_count}</strong> trials answered
              {savingDraft ? ' · Saving draft…' : statusNotice ? ` · ${statusNotice}` : ''}
            </span>
            <span>Keys: 1=A · 2=B · 3={currentTrial?.kind === 'abx' ? 'X' : 'R'} · Space=Play/Pause · ←/→=Step</span>
          </div>
          <progress
            class="sx-progress"
            value={answeredCount}
            max={Math.max(1, pack.trial_count)}
            aria-label="Blind evaluation completion progress"
          ></progress>
        </div>

        <div class="flex flex-wrap gap-1.5" role="navigation" aria-label="Trial Navigation">
          {#each pack.trials as t, idx}
            {@const done = answers[t.id]?.answer === 'A' || answers[t.id]?.answer === 'B'}
            <button
              type="button"
              class={`sx-btn sx-mono px-2.5 py-1 text-xs ${
                idx === currentIndex
                  ? 'sx-btn-primary'
                  : done
                    ? 'sx-pill-good'
                    : ''
              }`}
              onclick={() => void goToTrial(idx)}
            >
              {t.index.toString().padStart(2, '0')}
            </button>
          {/each}
        </div>
      </section>

      <!-- Active Blind Trial Workspace -->
      {#if currentTrial}
        <section class="sx-card grid gap-4" aria-label={`Trial ${currentTrial.index} Audition and Rating`}>
          <div class="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span class="sx-pill uppercase">
                {currentTrial.kind === 'abx' ? 'ABX Discrimination' : 'Closer to Reference R'}
              </span>
              <h2 class="mt-1 text-lg font-bold">
                Trial {currentTrial.index} of {pack.trial_count}
              </h2>
              <p class="text-sm text-[var(--sx-muted)]">
                {#if currentTrial.kind === 'abx'}
                  Decide whether blinded stimulus <strong>X</strong> is identical to <strong>A</strong> or <strong>B</strong>.
                {:else}
                  Stimulus <strong>R</strong> is the uncorrupted original reference. Choose whether <strong>A</strong> or <strong>B</strong> sounds closer to <strong>R</strong>.
                {/if}
              </p>
            </div>
            <div class="flex gap-2">
              <button
                type="button"
                class="sx-btn"
                disabled={currentIndex === 0}
                onclick={() => void goToTrial(currentIndex - 1)}
              >
                ← Prev
              </button>
              <button
                type="button"
                class="sx-btn"
                disabled={currentIndex >= pack.trials.length - 1}
                onclick={() => void goToTrial(currentIndex + 1)}
              >
                Next →
              </button>
            </div>
          </div>

          <!-- Blind Stimulus Switcher & Loop Controls -->
          <div class="grid gap-3 rounded-lg border border-[var(--sx-border)] bg-[var(--sx-surface)] p-4">
            <div class="flex flex-wrap items-center gap-2">
              <button
                type="button"
                class="sx-btn sx-btn-primary min-w-28"
                disabled={loadingAudio}
                onclick={() => (playing ? stopAudio() : void startAudio())}
              >
                {loadingAudio ? 'Decoding…' : playing ? 'Pause Loop' : 'Play Loop'}
              </button>

              {#each currentTrial.stimuli as stim, i}
                <button
                  type="button"
                  class={`sx-btn min-w-24 text-base font-bold ${activeStim === stim ? 'sx-btn-active' : ''}`}
                  aria-pressed={activeStim === stim}
                  disabled={loadingAudio}
                  onclick={() => switchStimulus(stim)}
                >
                  [{i + 1}] {stim}
                </button>
              {/each}
            </div>

            <div class="grid gap-2 sm:grid-cols-3">
              <div>
                <label for="loop-start" class="block text-xs text-[var(--sx-muted)]">
                  Loop Start ({loopStart.toFixed(1)}s)
                </label>
                <input
                  id="loop-start"
                  type="range"
                  min={0}
                  max={Math.max(0.5, loopEnd - 0.5)}
                  step={0.1}
                  bind:value={loopStart}
                  onchange={() => {
                    if (playing) void startAudio();
                  }}
                  class="sx-control-accent w-full"
                />
              </div>
              <div>
                <label for="loop-end" class="block text-xs text-[var(--sx-muted)]">
                  Loop End ({loopEnd.toFixed(1)}s)
                </label>
                <input
                  id="loop-end"
                  type="range"
                  min={Math.min(durationSec, loopStart + 0.5)}
                  max={durationSec}
                  step={0.1}
                  bind:value={loopEnd}
                  onchange={() => {
                    if (playing) void startAudio();
                  }}
                  class="sx-control-accent w-full"
                />
              </div>
              <div class="flex items-end">
                <span class="sx-mono text-xs text-[var(--sx-muted)]">
                  Playhead: {playPos.toFixed(2)}s / {durationSec.toFixed(2)}s (8 ms equal-power crossfade)
                </span>
              </div>
            </div>
          </div>

          <!-- Blind Response Controls -->
          <div class="grid gap-4 md:grid-cols-2">
            <fieldset class="grid gap-2 rounded-lg border border-[var(--sx-border)] p-3.5">
              <legend class="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
                Your Judgment (Required)
              </legend>
              <label class="sx-choice text-sm font-medium">
                <input
                  type="radio"
                  name={`ans-${currentTrial.id}`}
                  value="A"
                  checked={currentAnswer.answer === 'A'}
                  onchange={() => updateAnswer({ answer: 'A' })}
                />
                <span>
                  {currentTrial.kind === 'abx' ? 'X is identical to A' : 'A is closer to Reference R'}
                </span>
              </label>
              <label class="sx-choice text-sm font-medium">
                <input
                  type="radio"
                  name={`ans-${currentTrial.id}`}
                  value="B"
                  checked={currentAnswer.answer === 'B'}
                  onchange={() => updateAnswer({ answer: 'B' })}
                />
                <span>
                  {currentTrial.kind === 'abx' ? 'X is identical to B' : 'B is closer to Reference R'}
                </span>
              </label>
            </fieldset>

            <fieldset class="grid gap-2 rounded-lg border border-[var(--sx-border)] p-3.5">
              <legend class="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
                Confidence
              </legend>
              <div class="flex flex-wrap gap-4">
                {#each ['low', 'medium', 'high'] as const as level}
                  <label class="sx-choice text-sm capitalize">
                    <input
                      type="radio"
                      name={`conf-${currentTrial.id}`}
                      value={level}
                      checked={currentAnswer.confidence === level}
                      onchange={() => updateAnswer({ confidence: level })}
                    />
                    <span>{level}</span>
                  </label>
                {/each}
              </div>
              <label for="trial-notes" class="mt-1 block text-xs text-[var(--sx-muted)]">
                Optional Perceptual Notes (treble air, stereo width, hi-hat crispness, artifacts)
              </label>
              <input
                id="trial-notes"
                type="text"
                value={currentAnswer.notes}
                oninput={(e) => updateAnswer({ notes: (e.currentTarget as HTMLInputElement).value })}
                placeholder="Notes saved automatically…"
                class="w-full rounded-md border border-[var(--sx-border)] bg-[var(--sx-surface)] px-2.5 py-1.5 text-sm"
              />
            </fieldset>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--sx-border)] pt-3">
            <button type="button" class="sx-btn" onclick={exportJson}>
              Export Answers JSON
            </button>
            <button
              type="button"
              class="sx-btn sx-btn-primary"
              disabled={!allAnswered || submitting}
              onclick={openUnblindDialog}
            >
              {submitting
                ? 'Scoring & Saving…'
                : allAnswered
                  ? 'Complete & Unblind Results'
                  : `Answer Remaining ${pack.trial_count - answeredCount} Trials to Unblind`}
            </button>
          </div>
        </section>
      {/if}

      <!-- Unblinding Confirmation Dialog (modern-web-guidance: dialog) -->
      <dialog
        bind:this={unblindDialog}
        class="sx-dialog"
        aria-labelledby="unblind-dialog-title"
        onclose={handleDialogClose}
      >
        <h1 id="unblind-dialog-title" class="text-lg font-bold">
          Confirm Submission &amp; Reveal Answer Key
        </h1>
        <p class="mt-2 text-sm text-[var(--sx-muted)]">
          All {pack.trial_count} trials are answered. Confirming will write your permanent response
          JSON to the server (`data/runs/{pack.id}/`) and reveal the concealed codec, system, and
          binomial score breakdown for this pack.
        </p>
        <form method="dialog" class="mt-5 flex justify-end gap-2">
          <!-- svelte-ignore a11y_autofocus -->
          <button type="submit" value="cancel" class="sx-btn" autofocus>Cancel</button>
          <button type="submit" value="confirm" class="sx-btn sx-btn-primary">
            Reveal Blinded Results
          </button>
        </form>
      </dialog>

      <!-- Unblinded Statistical Report (Rendered ONLY after submission confirmation) -->
      {#if reportResult?.unblinded && reportResult.report}
        {@const rep: AbxUnblindedReport = reportResult.report}
        <section class="sx-card grid gap-4" aria-label="Unblinded Statistical Summary">
          <div>
            <span class="sx-pill sx-pill-good">Saved: {reportResult.saved_file}</span>
            <h2 class="mt-1 text-xl font-bold">Unblinded P123 Listening Results</h2>
          </div>

          <div class="grid gap-3 md:grid-cols-3">
            <div class="rounded-lg border border-[var(--sx-border)] p-3.5">
              <div class="text-xs font-semibold text-[var(--sx-muted)]">ABX Audibility (Ref vs Untreated)</div>
              <div class="sx-mono mt-1 text-lg font-bold">{formatPct(rep.abx_audibility)}</div>
              <div class="sx-mono text-xs text-[var(--sx-muted)]">
                Exact 2-sided p = {rep.abx_audibility.p_value_two_sided.toFixed(4)}
              </div>
            </div>
            <div class="rounded-lg border border-[var(--sx-border)] p-3.5">
              <div class="text-xs font-semibold text-[var(--sx-muted)]">Closer: New Chain vs Untreated</div>
              <div class="sx-mono mt-1 text-lg font-bold">{formatPct(rep.closer_new_vs_untreated)}</div>
              <div class="sx-mono text-xs text-[var(--sx-muted)]">
                Exact 2-sided p = {rep.closer_new_vs_untreated.p_value_two_sided.toFixed(4)}
              </div>
            </div>
            <div class="rounded-lg border border-[var(--sx-border)] p-3.5">
              <div class="text-xs font-semibold text-[var(--sx-muted)]">Closer: New Chain vs Envelope Only</div>
              <div class="sx-mono mt-1 text-lg font-bold">{formatPct(rep.closer_new_vs_envelope)}</div>
              <div class="sx-mono text-xs text-[var(--sx-muted)]">
                Exact 2-sided p = {rep.closer_new_vs_envelope.p_value_two_sided.toFixed(4)}
              </div>
            </div>
          </div>

          <div class="grid gap-3 md:grid-cols-2">
            <div class="rounded-lg border border-[var(--sx-border)] p-3">
              <h3 class="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
                By Physical Category
              </h3>
              <ul class="grid gap-1 text-sm">
                {#each Object.entries(rep.by_category) as [cat, stat]}
                  <li class="flex justify-between sx-mono">
                    <span class="font-semibold">{cat}</span>
                    <span>{formatPct(stat)} (p={stat.p_value_two_sided.toFixed(3)})</span>
                  </li>
                {/each}
              </ul>
            </div>
            <div class="rounded-lg border border-[var(--sx-border)] p-3">
              <h3 class="mb-2 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
                By Listener Confidence
              </h3>
              <ul class="grid gap-1 text-sm">
                {#each Object.entries(rep.by_confidence) as [conf, stat]}
                  <li class="flex justify-between sx-mono">
                    <span class="capitalize font-semibold">{conf}</span>
                    <span>{formatPct(stat)}</span>
                  </li>
                {/each}
              </ul>
            </div>
          </div>

          <div>
            <h3 id="abx-trial-breakdown" class="mb-2 text-sm font-semibold">Per-Trial Breakdown</h3>
            <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
            <div tabindex="0" role="region" aria-labelledby="abx-trial-breakdown" class="sx-table-region">
              <table class="sx-table">
                <thead>
                  <tr>
                    <th>Trial</th>
                    <th>Kind</th>
                    <th>Category</th>
                    <th>Case</th>
                    <th>A Was</th>
                    <th>B Was</th>
                    <th>Target</th>
                    <th>Pick</th>
                    <th>Confidence</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {#each rep.trials as row}
                    <tr>
                      <th scope="row">{row.trial_id}</th>
                      <td style="--cell-label: 'Kind'">{row.kind}</td>
                      <td style="--cell-label: 'Category'">{row.category}</td>
                      <td style="--cell-label: 'Case'">{row.case_id}</td>
                      <td style="--cell-label: 'A Was'">{row.a_is}</td>
                      <td style="--cell-label: 'B Was'">{row.b_is}</td>
                      <td style="--cell-label: 'Target'">{row.target_or_winner}</td>
                      <td style="--cell-label: 'Pick'">{row.answer}</td>
                      <td style="--cell-label: 'Confidence'">{row.confidence}</td>
                      <td style="--cell-label: 'Result'">{row.matched ? 'HIT' : 'MISS'}</td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          </div>

          {#if rep.credits.length > 0}
            <div>
              <h3 class="mb-2 text-sm font-semibold">Source Excerpt Credits</h3>
              <ul class="grid gap-1 text-xs text-[var(--sx-muted)]">
                {#each rep.credits as c}
                  <li>
                    <strong>{c.title}</strong> — {c.author} (<a href={c.source} target="_blank" rel="noreferrer">source</a>, {c.license})
                  </li>
                {/each}
              </ul>
            </div>
          {/if}
        </section>
      {/if}
    {/if}
  </main>
</RootLayout>
