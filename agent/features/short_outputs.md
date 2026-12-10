- **Short outputs.** Everything a command prints stays in your context and is read again with every later request.
  Make your scripts print a short summary (the numbers you need, a few lines) and write the details to a file; read long
  files only in the parts you need (`head`, `sed -n`, `jq`), and give commands a small `max_output_tokens`.
