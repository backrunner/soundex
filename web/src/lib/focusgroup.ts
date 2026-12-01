/**
 * Conditionally load the focusgroup polyfill only when the browser lacks
 * native HTML `focusGroup` reflection support (per modern-web-guidance `tabs`).
 */
export async function ensureFocusGroupPolyfill(): Promise<void> {
  if (typeof window === 'undefined' || typeof HTMLElement === 'undefined') {
    return;
  }
  if (!Object.hasOwn(HTMLElement.prototype, 'focusGroup')) {
    await import('@microsoft/focusgroup-polyfill');
  }
}
