# Player 1: W/S or the up/down arrow keys. The keys come from Rust through Refugee.host.
class PlayerHuman < PlayerBase
  def initialize
    super("Human", :left)
  end

  def think(game, dt)
    up = Refugee.host("key_down", "w") || Refugee.host("key_down", "up")
    down = Refugee.host("key_down", "s") || Refugee.host("key_down", "down")
    return -1 if up && !down
    return 1 if down && !up
    0
  end

  def color
    [0.45, 0.75, 1.0]
  end
end
