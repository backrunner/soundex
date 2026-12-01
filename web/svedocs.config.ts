import { defineConfig } from 'svedocs/config';

export default defineConfig({
  site: {
    name: 'SoundEx',
    title: 'SoundEx — Restoration Workbench & Docs',
    description:
      'Causal lossy-audio high-frequency spectral and stereo restoration engine, interactive Audio Lab, and blinded ABX studio.',
    url: 'https://soundex.local'
  },
  theme: {
    defaultMode: 'system',
    palette: {
      accent: 'cyan'
    },
    brand: {
      label: 'SoundEx',
      href: '/'
    },
    nav: [
      { label: 'Docs', href: '/docs' },
      { label: 'Audio Lab', href: '/workbench' },
      { label: 'ABX Studio', href: '/abx' }
    ],
    home: {
      kicker: 'Causal Audio Restoration · Native Rust Engine',
      primaryAction: {
        label: 'Launch Audio Lab',
        href: '/workbench'
      },
      secondaryAction: {
        label: 'Blind ABX Studio',
        href: '/abx'
      }
    },
    footer: {
      text: 'SoundEx (Apache-2.0) — Native Rust DSP + Causal GRU Restoration Workbench',
      links: [
        { label: 'Documentation', href: '/docs' },
        { label: 'Audio Lab', href: '/workbench' },
        { label: 'ABX Studio', href: '/abx' }
      ]
    }
  },
  search: {
    enabled: true,
    provider: 'local',
    scope: 'all'
  },
  checks: {
    assets: true,
    externalLinks: false,
    translations: false
  },
  i18n: {
    defaultLocale: 'en',
    locales: [{ code: 'en', label: 'English', hreflang: 'en' }]
  },
  source: {
    editBaseUrl: 'https://github.com/backrunner/soundex/edit/main/web'
  }
});
