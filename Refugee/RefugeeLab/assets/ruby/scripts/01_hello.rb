# Plain printing: puts and print go to the engine's log, not a console.
puts "Hello from Ruby #{RUBY_VERSION}"
puts "1 + 2 + ... + 10 = #{(1..10).sum}"
print "print works too, "
puts "and so does Refugee.log"
Refugee.log("this line came straight from Refugee.log")
