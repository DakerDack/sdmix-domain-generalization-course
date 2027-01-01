$ErrorActionPreference='Stop'
$root=(Resolve-Path 'reports/handoff/source/defense12_abc').Path
$source=Join-Path $root 'draft/checked.pptx'
$target=Join-Path $root 'draft/adjusted.pptx'
Copy-Item -LiteralPath $source -Destination $target
$data=Get-Content -LiteralPath (Join-Path $root 'data.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$app=New-Object -ComObject PowerPoint.Application
$d=$null
try{
 $d=$app.Presentations.Open($target,0,0,0)
 $k=0
 foreach($slide in $d.Slides){foreach($shape in $slide.Shapes){if($shape.HasChart -eq -1){
  $spec=$data.charts[$k];$k++
  if($slide.SlideIndex -ne $spec.slide){throw 'Chart ordering changed'}
  $ch=$shape.Chart;$plot=$ch.PlotArea
  for($s=1;$s -le $ch.SeriesCollection().Count;$s++){
   $ser=$ch.SeriesCollection($s)
   for($j=1;$j -le $ser.Points().Count;$j++){
    $label=$ser.Points($j).DataLabel
    $label.Format.TextFrame2.WordWrap=0
    $value=[double]$spec.values[$s-1][$j-1]
    $err=0.0;if($null -ne $spec.errors){$err=[double]$spec.errors[$s-1][$j-1]}
    if($spec.horizontal){
     $label.Left=[single]($plot.InsideLeft+($value+$err)/$spec.maximum*$plot.InsideWidth+4)
    }else{
     $label.Top=[single]($plot.InsideTop+(1-($value+$err)/$spec.maximum)*$plot.InsideHeight-$label.Height-3)
    }
   }
  }
 }}}
 if($k -ne 11){throw "Chart count $k"}
 $d.Save()
 Write-Output 'Native labels positioned beyond the error-bar tips; values unchanged'
}finally{if($null -ne $d){$d.Close()};if($app.Presentations.Count -eq 0){$app.Quit()}}
