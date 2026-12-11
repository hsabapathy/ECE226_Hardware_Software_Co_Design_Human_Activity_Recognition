open_component myproject.comp -reset
add_files [list myproject.cpp]
add_files -tb [list myproject-top.cpp]
set_top myproject
puts "Running: set_top myproject"
set_part xc7z020-clg400-1
puts "Running: set_part xc7z020-clg400-1"
create_clock -period 10
csynth_design

exit