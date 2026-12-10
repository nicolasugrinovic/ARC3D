   **Scene object list first.** Before the specs, look at each camera at a few keyframes and write
   `derived/objects_vNNN.json` with your script: every kind of object the photos show (railings, fences, signs, benches,
   median blocks, landmarks, ...), where and in which photo. Give each sub-agent its part's entries; it reports the ids
   that build them. Each entry ends `built_as` (those ids) or `omitted` (why); name the list in the recipe as `objects`:
   `specs check` refuses an entry with neither, or with ids the recipe does not build. List the omitted ones under the
   README's limitations.
