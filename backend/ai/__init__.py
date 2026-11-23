"""AI hub: local models, custom providers and the per-task routing between them.

Layout (read in this order):

    store      saved providers + which provider/model each task uses
    machine    what this computer can run (VRAM, RAM, CPU)
    download   resumable model downloads with progress
    catalog    the curated models, which are installed, which fit
    runtimes   starting/stopping the local engines (llama-server, ace-server, sd)
    clients    talking to a provider over HTTP (OpenAI-style, ACE-Step, A1111)
    router     "for this task, who answers?" -> a Target
    llm        chat helpers on top of the router (text, vision, JSON)

The feature modules (subtitles, music, vision, ideas, effects_ai, image,
improve) only ever ask the router for a Target, so adding a provider never
touches them.
"""
