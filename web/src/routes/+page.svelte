<script lang="ts">
  import { DocsApp } from 'svedocs/theme';
  import themeComponents from 'virtual:svedocs/theme-components';
  import loadSearch from 'virtual:svedocs/search-loader';

  export let data;
</script>

<DocsApp
  page={data.page}
  pages={data.pages}
  tree={data.tree}
  search={data.search}
  config={data.config}
  content={data.content}
  layout={data.layout}
  {themeComponents}
  {loadSearch}
>
  <svelte:fragment slot="landing">
    <section class="mx-auto grid max-w-6xl gap-10 px-4 py-10 sm:px-6 lg:py-16">
      <div class="grid gap-6 lg:grid-cols-[1.3fr_1fr] lg:items-center">
        <div class="grid gap-4">
          <p class="text-xs font-semibold uppercase tracking-widest text-[var(--sx-accent)]">
            Causal Lossy Audio Restoration · Rust + GRU
          </p>
          <h1 class="text-4xl font-extrabold tracking-tight sm:text-5xl">
            Restore missing brilliance, spectral detail, and treble stereo width.
          </h1>
          <p class="max-w-2xl text-base text-[var(--sx-muted)]">
            SoundEx reconstructs lossy-compressed music in real time using a causal 256-point STFT
            pipeline, bounded P115-A envelope prediction, PCG32 retained-band hole filling, and the
            P121 9-hop delayed-mid treble stereo stage — while keeping low frequencies strictly untouched.
          </p>
          <div class="flex flex-wrap gap-3 pt-1">
            <a class="sx-btn sx-btn-primary px-5 py-2.5 text-base" href="/workbench">
              Launch Audio Lab
            </a>
            <a class="sx-btn px-5 py-2.5 text-base" href="/abx">Blind ABX Studio (27 Trials)</a>
            <a class="sx-btn px-5 py-2.5 text-base" href="/docs">Read Architecture Docs</a>
          </div>
        </div>

        <div class="sx-card grid gap-3 bg-[var(--sx-surface)]">
          <div class="flex items-center justify-between border-b border-[var(--sx-border)] pb-2 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
            <span>Native P123 Stream Pipeline</span>
            <span class="sx-pill sx-pill-good sx-mono">0.32 ms / hop</span>
          </div>
          <div class="grid gap-2 text-sm">
            <div class="flex items-center justify-between rounded border border-[var(--sx-border)] px-3 py-2">
              <span>1. Causal STFT + Cutoff Detector</span>
              <span class="sx-mono text-xs text-[var(--sx-muted)]">256 pt / 128 hop</span>
            </div>
            <div class="flex items-center justify-between rounded border border-[var(--sx-border)] px-3 py-2">
              <span>2. Bounded Envelope + Hole Fill</span>
              <span class="sx-mono text-xs text-[var(--sx-muted)]">219,297 params</span>
            </div>
            <div class="flex items-center justify-between rounded border border-[var(--sx-border)] px-3 py-2">
              <span>3. P121 Learned Treble Stereo</span>
              <span class="sx-mono text-xs text-[var(--sx-muted)]">+235,809 params</span>
            </div>
            <div class="flex items-center justify-between rounded border border-[var(--sx-border)] px-3 py-2">
              <span>4. SmoothKnee Limiter + Policy</span>
              <span class="sx-mono text-xs text-[var(--sx-muted)]">256f fixed buffer</span>
            </div>
          </div>
        </div>
      </div>

      <div class="grid gap-4 md:grid-cols-3">
        <a href="/workbench" class="sx-card block transition-colors hover:border-[var(--sx-accent)]">
          <h2 class="text-base font-bold">Real-Time Stream Mode</h2>
          <p class="mt-1.5 text-sm text-[var(--sx-muted)]">
            Stream WAV, FLAC, MP3, AAC/M4A, or OGG audio through live <code>RealtimeProcessor</code>
            hops with before/after dBFS spectrum, waterfall, and per-hop latency monitoring.
          </p>
        </a>
        <a href="/workbench" class="sx-card block transition-colors hover:border-[var(--sx-accent)]">
          <h2 class="text-base font-bold">One-Shot Batch Lab</h2>
          <p class="mt-1.5 text-sm text-[var(--sx-muted)]">
            Compare long-term average spectra, full-track spectrograms, stereo width deltas,
            and instantaneous click-free Wet/Dry/Delta auditioning with 16/24/32f WAV export.
          </p>
        </a>
        <a href="/abx" class="sx-card block transition-colors hover:border-[var(--sx-accent)]">
          <h2 class="text-base font-bold">Blinded P123 ABX Studio</h2>
          <p class="mt-1.5 text-sm text-[var(--sx-muted)]">
            Complete the 27-trial P123 audibility and closer-to-reference listening study with an
            8 ms equal-power crossfade player, persistent drafts, and exact binomial scoring.
          </p>
        </a>
      </div>
    </section>
  </svelte:fragment>
</DocsApp>
