/**
 * Observe container visibility using CSS `contentvisibilityautostatechange`
 * with an IntersectionObserver fallback (per modern-web-guidance: efficient-background-processing).
 */
export function observeCardVisibility(
  element: HTMLElement,
  onVisibilityChange: (visible: boolean) => void
): () => void {
  if (typeof window === 'undefined') {
    return () => {};
  }

  if ('contentVisibility' in document.documentElement.style) {
    const handler = (event: Event) => {
      const cvEvent = event as Event & { skipped?: boolean };
      onVisibilityChange(!cvEvent.skipped);
    };
    element.addEventListener('contentvisibilityautostatechange', handler);
    return () => {
      element.removeEventListener('contentvisibilityautostatechange', handler);
    };
  }

  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          onVisibilityChange(entry.isIntersecting);
        }
      },
      { threshold: 0.01 }
    );
    observer.observe(element);
    return () => observer.disconnect();
  }

  onVisibilityChange(true);
  return () => {};
}
