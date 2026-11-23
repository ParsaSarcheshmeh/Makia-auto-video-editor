"""Tools for editing a video by hand, with the AI doing the fiddly parts.

    looks      a custom "look" for one subtitle: described in words, designed, drawn exactly, checked
    pictures   a picture described in words: painted several ways, checked, sharpened when chosen
    subtitles  an accurate transcript (two listeners and a vote) with its doubtful words listed

The Auto Edit package (`auto`) runs a whole video by itself; this package is the other way round: every
call does one small thing the person asked for and returns choices, never changing the project itself.
The studio decides what to keep.
"""
