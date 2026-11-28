# A script that fails on purpose. The engine reports the error and carries on.
puts "about to fail, on purpose:"

def damage_player(target)
  target.take_damage(5)
end

damage_player(nil)
puts "this line never runs"
