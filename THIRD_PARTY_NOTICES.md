# Third-party notices

## Fonts

The fonts named below are licensed under the SIL Open Font License 1.1.
Their copyright notices and full license terms are in the linked files.

- Desktop font assets: [Anton](fonts/OFL-Anton.txt),
  [Bebas Neue](fonts/OFL-Bebas-Neue.txt), [Lalezar](fonts/OFL-Lalezar.txt),
  [Markazi Text](fonts/OFL-Markazi-Text.txt), [Montserrat](fonts/OFL-Montserrat.txt),
  and [Vazirmatn](fonts/OFL-Vazirmatn.txt).
- Fonts included by the web build through Fontsource: [Figtree](fonts/OFL-Figtree.txt),
  [Geist Mono](fonts/OFL-Geist-Mono.txt), and [Vazirmatn](fonts/OFL-Vazirmatn.txt).

## Persian word-frequency data

The Persian word list embedded in the Studio server binary
(`rust/crates/server/data/fa_words.txt.gz` in the source repository) is adapted
from [FrequencyWords (Hermit Dave), 2018 Persian full word list][frequencywords],
derived from the [OpenSubtitles 2018 corpus][opensubtitles].

This adaptation keeps Persian spellings above the frequency threshold, folds
equivalent letter forms, combines their counts, sorts by frequency, and removes
the original counts. The adapted data is licensed under
[Creative Commons Attribution-ShareAlike 4.0 International][cc-by-sa]. This
license applies to the adapted data, not the surrounding Studio code.

[frequencywords]: https://github.com/hermitdave/FrequencyWords/blob/master/content/2018/fa/fa_full.txt
[opensubtitles]: https://opus.nlpl.eu/OpenSubtitles/corpus/version/OpenSubtitles
[cc-by-sa]: https://creativecommons.org/licenses/by-sa/4.0/
