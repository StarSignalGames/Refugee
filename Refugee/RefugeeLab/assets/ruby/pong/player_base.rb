# Base class for a Pong player. A subclass decides how the paddle moves by overriding `think`.
class PlayerBase
  WIDTH = 16.0
  HEIGHT = 110.0
  SPEED = 520.0 # pixels per second

  attr_reader :name, :side, :x, :y, :score

  # side is :left or :right.
  def initialize(name, side)
    @name = name
    @side = side
    @score = 0
    @x = 0.0
    @y = 0.0
  end

  # Called by RubyPong when the player is registered, and after every point.
  def reset(game)
    @x = @side == :left ? 40.0 : game.width - 40.0 - WIDTH
    @y = (game.height - HEIGHT) / 2.0
  end

  def score_point
    @score += 1
  end

  def center_y
    @y + HEIGHT / 2.0
  end

  # Returns -1 (move up), 0 (stay) or 1 (move down). Subclasses override this.
  def think(game, dt)
    raise NotImplementedError, "#{self.class} must define think"
  end

  def update(game, dt)
    move(game, think(game, dt) * SPEED * dt)
  end

  def render(game)
    game.rect(@x, @y, WIDTH, HEIGHT, color)
  end

  def color
    [0.9, 0.9, 0.95]
  end

  private

  def move(game, distance)
    @y += distance
    @y = @y.clamp(0.0, game.height - HEIGHT)
  end
end
