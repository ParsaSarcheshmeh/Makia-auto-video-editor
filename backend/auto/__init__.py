"""Auto Edit: turns a raw talking-head lesson into a finished, reviewable video.

Read the modules in the order a job runs them:

    options     what the user can ask for, validated and clamped
    jobs        one folder per job on disk, its state file and progress events
    audio_clean noise removal + loudness, with a measurement that proves it helped
    transcript  speech to text in two passes, AI correction, audio re-check
    planner     where pictures, zooms and highlights go (rules decide, a model proposes)
    assets      pictures (and optional music) made, judged and remade until good
    render      one ffmpeg pass: edit + pictures + sound + subtitles
    pipeline    runs all of the above and writes the editable project
    api         the HTTP endpoints the studio calls

Everything the pipeline decides is written to the job's `project.json` in the
same shape the studio already uses (captions, overlays, texts, tracks, edit),
so the Review tab can open it and every item stays editable by hand.
"""
