# on_update(dt) is called by the engine every frame, once this script has run.
$elapsed = 0.0
$ticks = 0

def on_update(dt)
  $elapsed += dt
  $ticks += 1
  return if $elapsed < 1.0
  puts format("on_update: %d frames in %.1f s", $ticks, $elapsed)
  $elapsed = 0.0
  $ticks = 0
end

puts "on_update is installed and runs every frame"
