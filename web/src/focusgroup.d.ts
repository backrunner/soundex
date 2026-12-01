import 'svelte/elements';

declare module 'svelte/elements' {
  export interface HTMLAttributes<T extends EventTarget> {
    focusgroup?: string | null | undefined;
    focusgroupstart?: string | boolean | null | undefined;
  }
}

export {};
