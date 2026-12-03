# Ordinary Ruby: classes, blocks and string formatting.
class Enemy
  attr_reader :name, :health

  def initialize(name, health)
    @name = name
    @health = health
  end

  def hit(damage)
    @health = [@health - damage, 0].max
    puts "#{@name} takes #{damage} damage, #{@health} health left"
  end

  def defeated? = @health.zero?
end

goblin = Enemy.new("Goblin", 10)
[4, 4, 4].each { |damage| goblin.hit(damage) }
puts "defeated: #{goblin.defeated?}"
