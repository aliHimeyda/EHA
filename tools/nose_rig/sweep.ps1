# Ince ayar taramasi: her varyant icin rig uret, TS butunluk ozetini al.
# Kullanim: powershell -File sweep.ps1   (EHA kokunden calistirin)
$root = "C:\Users\Hafizoglu\Desktop\EHA"
$variants = [ordered]@{
  "base"     = '{}'
  "sx16"     = '{"tip_projection":{"sx":1.6},"tip_rotation":{"sx":1.6}}'
  "sx20_sz109" = '{"tip_projection":{"sx":2.0,"sz":1.09},"tip_rotation":{"sx":2.0,"sz":1.09}}'
  "relax_r28" = '{"tip_projection":{"r1":28.0},"tip_rotation":{"r1":28.0},"_relax_cross_zero":{"tip_projection":["dorsal_peak"],"tip_rotation":["dorsal_peak"]}}'
  "relax_r30_sx16" = '{"tip_projection":{"r1":30.0,"sx":1.6},"tip_rotation":{"r1":30.0,"sx":1.6},"_relax_cross_zero":{"tip_projection":["dorsal_peak"],"tip_rotation":["dorsal_peak"]}}'
}
foreach ($name in $variants.Keys) {
  $dir = "$root\out\rig_sweep\$name"
  New-Item -ItemType Directory -Force $dir | Out-Null
  [IO.File]::WriteAllText("$dir\override.json", $variants[$name])
  python "$root\tools\nose_rig\build_rig.py" "$root\out\flame2023_open.npz" $dir "@$dir\override.json" | Out-Null
  if ($LASTEXITCODE -ne 0) { "$name : rig uretilemedi"; continue }
  $env:TUNE = "1"; $env:NOSE_RIG_PATH = "$dir\nose_rig_v1.json"
  Push-Location "$root\nose-editor"; npx vitest run test/tune.test.ts 2>&1 | Out-Null; Pop-Location
  Remove-Item Env:TUNE; Remove-Item Env:NOSE_RIG_PATH
  Copy-Item "$root\out\validation\tune.json" "$dir\tune.json"
  "===== $name ====="
  python "$root\tools\nose_rig\tune_summary.py" "$dir\tune.json" | Select-String "KOSELER|CIFT|dorsal_hump=-4|tip_rotation=15|tip_projection=-4"
}
