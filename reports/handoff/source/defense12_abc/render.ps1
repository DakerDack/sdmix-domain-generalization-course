param([string]$Stem='draft/checked')
$ErrorActionPreference='Stop'
$folder=(Resolve-Path 'reports/handoff/source/defense12_abc').Path
$file=(Resolve-Path (Join-Path $folder ($Stem+'.pptx'))).Path
$base=[IO.Path]::Combine([IO.Path]::GetDirectoryName($file),[IO.Path]::GetFileNameWithoutExtension($file))
$app=New-Object -ComObject PowerPoint.Application
$d=$null
try{
 $d=$app.Presentations.Open($file,-1,0,0)
 $d.SaveAs($base+'.pdf',32)
 foreach($s in $d.Slides){$s.Export($base+$s.SlideIndex+'.png','PNG',1600,900)}
 Write-Output "Exported $($d.Slides.Count) slides through PowerPoint"
}finally{if($null -ne $d){$d.Close()};if($app.Presentations.Count -eq 0){$app.Quit()}}
