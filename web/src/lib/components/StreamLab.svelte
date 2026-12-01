<script lang="ts">
  import { onDestroy } from 'svelte';
  import type { StreamTelemetry, TrackSummary } from '#lib/types.js';
  import SpectrumCanvas from './SpectrumCanvas.svelte';
  import LatencyCanvas from './LatencyCanvas.svelte';

  interface Props {
    track: TrackSummary | null;
    presetId: string;
  }

  let { track, presetId }: Props = $props();

  type AuditionMode = 'wet' | 'dry' | 'delta';

  let streaming = $state(false);
  let paused = $state(false);
  let loopPlayback = $state(true);
  let auditionMode = $state<AuditionMode>('wet');
  let statusMessage = $state('Ready to stream a loaded or uploaded track through RealtimeProcessor.');
  let errorMsg = $state('');
  let telemetry = $state<StreamTelemetry | null>(null);
  let updateSeq = $state(0);
  let currentTrackId = '';

  let ws: WebSocket | null = null;
  let audioCtx: AudioContext | null = null;
  let workletNode: AudioWorkletNode | null = null;
  let lastAppliedPreset = '';

  $effect(() => {
    if (track && track.track_id !== currentTrackId) {
      if (streaming) {
        stopStream();
      }
      currentTrackId = track.track_id;
    }
  });

  $effect(() => {
    if (streaming && ws && ws.readyState === WebSocket.OPEN && presetId && presetId !== lastAppliedPreset) {
      lastAppliedPreset = presetId;
      ws.send(JSON.stringify({ type: 'set_preset', preset_id: presetId }));
      workletNode?.port.postMessage({ type: 'reset' });
    }
  });

  async function startStream() {
    if (!track) return;
    stopStream();
    errorMsg = '';
    statusMessage = 'Initializing AudioWorklet and WebSocket stream…';

    try {
      const ctx = new AudioContext({ sampleRate: track.sample_rate });
      await ctx.audioWorklet.addModule('/worklets/soundex-stream-processor.js');
      const node = new AudioWorkletNode(ctx, 'soundex-stream-processor', {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2]
      });
      node.connect(ctx.destination);
      node.port.postMessage({
        type: 'config',
        channels: track.channels,
        sourceSampleRate: track.sample_rate
      });
      node.port.postMessage({ type: 'mode', mode: auditionMode });
      await ctx.resume();

      audioCtx = ctx;
      workletNode = node;
      lastAppliedPreset = presetId;

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const socket = new WebSocket(`${proto}//${window.location.host}/api/stream/ws`);
      socket.binaryType = 'arraybuffer';
      ws = socket;

      socket.onopen = () => {
        streaming = true;
        paused = false;
        statusMessage = `Streaming ${track.name} (${track.sample_rate} Hz, ${track.channels}ch)`;
        socket.send(
          JSON.stringify({
            type: 'start',
            track_id: track.track_id,
            preset_id: presetId,
            loop_playback: loopPlayback
          })
        );
      };

      socket.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'telemetry') {
            telemetry = msg as StreamTelemetry;
            updateSeq++;
            paused = msg.paused;
          } else if (msg.type === 'error') {
            errorMsg = msg.message || 'Stream worker reported an error.';
          } else if (msg.type === 'ended') {
            paused = true;
            statusMessage = 'Reached end of audio stream.';
          }
          return;
        }

        if (ev.data instanceof ArrayBuffer && workletNode) {
          const view = new DataView(ev.data);
          if (view.byteLength < 16 || view.getUint32(0, true) !== 0x53584850) return;
          const hopFrames = view.getUint16(12, true);
          const ch = view.getUint16(14, true);
          const count = hopFrames * ch;
          const all = new Float32Array(ev.data, 16, count * 2);
          const dry = all.slice(0, count);
          const wet = all.slice(count, count * 2);
          workletNode.port.postMessage({ type: 'samples', dry, wet }, [
            dry.buffer,
            wet.buffer
          ]);
        }
      };

      socket.onerror = () => {
        errorMsg = 'WebSocket connection to /api/stream/ws failed. Ensure soundex-server is running.';
      };

      socket.onclose = () => {
        streaming = false;
        paused = false;
      };
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
      stopStream();
    }
  }

  function togglePause() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    paused = !paused;
    ws.send(JSON.stringify({ type: paused ? 'pause' : 'resume' }));
    if (!paused) {
      audioCtx?.resume();
    }
  }

  function seekTo(frame: number) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    workletNode?.port.postMessage({ type: 'reset' });
    ws.send(JSON.stringify({ type: 'seek', frame }));
  }

  function setAudition(mode: AuditionMode) {
    auditionMode = mode;
    workletNode?.port.postMessage({ type: 'mode', mode });
  }

  function stopStream() {
    if (ws) {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'stop' }));
      }
      ws.close();
      ws = null;
    }
    if (workletNode) {
      workletNode.disconnect();
      workletNode = null;
    }
    if (audioCtx) {
      void audioCtx.close();
      audioCtx = null;
    }
    streaming = false;
    paused = false;
  }

  onDestroy(() => {
    stopStream();
  });

  function formatSec(frames: number, sr: number): string {
    if (!sr) return '0:00';
    const secs = Math.max(0, Math.floor(frames / sr));
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${s.toString().padStart(2, '0')}`;
  }
</script>

<div class="grid gap-4">
  <div class="sx-card flex flex-wrap items-center justify-between gap-3">
    <div class="flex flex-wrap items-center gap-2">
      {#if !streaming}
        <button
          type="button"
          class="sx-btn sx-btn-primary"
          disabled={!track}
          onclick={startStream}
        >
          Start Real-Time Stream
        </button>
      {:else}
        <button type="button" class="sx-btn" onclick={togglePause}>
          {paused ? 'Resume' : 'Pause'}
        </button>
        <button type="button" class="sx-btn" onclick={stopStream}>Stop</button>
      {/if}

      <label class="sx-choice ml-2 text-sm">
        <input
          type="checkbox"
          bind:checked={loopPlayback}
          onchange={() => {
            if (streaming && track) startStream();
          }}
        />
        <span>Loop</span>
      </label>
    </div>

    <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Live Audition Signal">
      <span class="mr-1 text-xs font-semibold uppercase tracking-wide text-[var(--sx-muted)]">
        Monitor:
      </span>
      <button
        type="button"
        class={`sx-btn ${auditionMode === 'wet' ? 'sx-btn-active' : ''}`}
        aria-pressed={auditionMode === 'wet'}
        onclick={() => setAudition('wet')}
      >
        Wet (Restored)
      </button>
      <button
        type="button"
        class={`sx-btn ${auditionMode === 'dry' ? 'sx-btn-active' : ''}`}
        aria-pressed={auditionMode === 'dry'}
        onclick={() => setAudition('dry')}
      >
        Dry (Aligned)
      </button>
      <button
        type="button"
        class={`sx-btn ${auditionMode === 'delta' ? 'sx-btn-active' : ''}`}
        aria-pressed={auditionMode === 'delta'}
        onclick={() => setAudition('delta')}
      >
        Delta (Wet - Dry)
      </button>
    </div>
  </div>

  {#if track}
    <div class="sx-card flex flex-wrap items-center gap-4">
      <span class="sx-mono text-xs text-[var(--sx-muted)]">
        {formatSec(telemetry?.frame_position ?? 0, track.sample_rate)} /
        {formatSec(track.total_frames, track.sample_rate)}
      </span>
      <input
        type="range"
        min={0}
        max={Math.max(1, track.total_frames)}
        value={telemetry?.frame_position ?? 0}
        class="sx-control-accent flex-1"
        aria-label="Seek real-time stream position"
        disabled={!streaming}
        onchange={(e) => seekTo(Number((e.currentTarget as HTMLInputElement).value))}
      />
      <span role="status" aria-live="polite" class="text-xs text-[var(--sx-muted)]">
        {errorMsg ? errorMsg : statusMessage}
      </span>
    </div>
  {/if}

  <SpectrumCanvas
    drySpectrumDb={telemetry?.dry_spectrum_db ?? []}
    wetSpectrumDb={telemetry?.wet_spectrum_db ?? []}
    sampleRate={telemetry?.sample_rate ?? track?.sample_rate ?? 48000}
    cutoffHz={telemetry?.detected_cutoff_hz ?? track?.detected_bandwidth_hz ?? 0}
    drySideMidDb={telemetry?.dry_side_mid_db ?? null}
    wetSideMidDb={telemetry?.wet_side_mid_db ?? null}
    {updateSeq}
  />

  <LatencyCanvas {telemetry} {updateSeq} />
</div>
