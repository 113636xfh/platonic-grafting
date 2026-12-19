$ErrorActionPreference="Stop"
Add-Type -AssemblyName System.Speech
$dir=Join-Path $PSScriptRoot "../../results/q4_o4_agent/expanded/slot_voice"
New-Item -ItemType Directory -Force $dir | Out-Null
$cases=Get-Content "$dir/../fixtures.json" -Raw -Encoding utf8 | ConvertFrom-Json
$synth=New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
for($i=0;$i -lt $cases.Length;$i++){
 if($i -lt 12){$synth.SelectVoice("Microsoft Huihui Desktop")}else{$synth.SelectVoice("Microsoft David Desktop")}
 $synth.SetOutputToWaveFile((Join-Path $dir "$i.wav"),$fmt)
 $synth.Speak($cases[$i][0])
 $synth.SetOutputToNull()
}
$synth.Dispose()
Get-ChildItem $dir | Measure-Object Length -Sum

