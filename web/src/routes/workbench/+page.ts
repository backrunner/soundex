import { svedocsPagePrerender } from 'svedocs/cloudflare';
import config from 'virtual:svedocs/config';
import pages from 'virtual:svedocs/page-index';
import tree from 'virtual:svedocs/tree';
import type { PageLoad } from './$types';

export const prerender = svedocsPagePrerender(undefined, config);

export const load: PageLoad = async () => {
  return {
    pages,
    tree,
    config
  };
};
