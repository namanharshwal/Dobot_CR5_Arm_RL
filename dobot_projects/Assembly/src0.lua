MoveJ((P1), "Speed=100  Accel=100")
SpeedS(70)
MoveJ((P83), "Speed=100  Accel=100  CP=100")
MoveJ((P2), "Speed=100  Accel=100  CP=100")
Move((P3), "SpeedS=100  AccelS=100")
DO(1,1)
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
Wait( math.ceil(2 * 1000) )
Move((P4), "SpeedS=47  AccelS=47")
Wait( math.ceil(2 * 1000) )
DO(1,0)
while true do
    Sleep(50)
    if DI(2) == 0 then
        break
    end
end
Wait( math.ceil(2 * 1000) )
Move((P3), "SpeedS=58  AccelS=52")
Move((P2), "SpeedS=100  AccelS=100  CP=100")
MoveJ((P83), "Speed=100  Accel=100  CP=100")
MoveJ((P5), "Speed=100  Accel=100  CP=100")
:: TAPPE_APPR ::
Move((P6), "SpeedS=39  AccelS=41")
Move((P7), "SpeedS=14  AccelS=14")
MoveJR({0,0,0,0,0,-8})
:: Tap_Sensor_Check ::
Sync()
if DI(4) == ON then
  MoveJR({0,0,0,0,0,-1})
  goto Tap_Sensor_Check
else
  goto TAPPE_PART_PLACE
end
:: TAPPE_PART_PLACE ::
MoveJR({0,0,0,0,0,-1.5})
Wait( math.ceil(2 * 1000) )
DO(1,1)
Wait( math.ceil(2 * 1000) )
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
MoveR({0,0,30})
MoveJ((P5), "Speed=83  Accel=100  CP=100")
MoveJ((P83), "Speed=83  Accel=100  CP=100")
MoveJ((P2), "Speed=100  Accel=100  CP=100")
Move((P28), "SpeedS=100  AccelS=100")
DO(1,1)
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
Move((P29), "SpeedS=38  AccelS=35")
Wait( math.ceil(2 * 1000) )
DO(1,0)
while true do
    Sleep(50)
    if DI(2) == 0 then
        break
    end
end
Wait( math.ceil(2 * 1000) )
Move((P28), "SpeedS=100  AccelS=100  CP=0")
MoveJ((P2), "Speed=100  Accel=100  CP=100")
MoveJ((P83), "Speed=100  Accel=100  CP=100")
MoveJ((P5), "Speed=100  Accel=100  CP=100")
:: SCREW_APPR ::
Move((P30), "SpeedS=100  AccelS=100")
Move((P31), "SpeedS=19  AccelS=14")
MoveJR({0,0,0,0,0,-10})
:: Screw_Sensor_Check ::
Sync()
if DI(3) == ON then
  MoveJR({0,0,0,0,0,-2})
  goto Screw_Sensor_Check
else
  goto SCREW_PART_PLACE
end
:: SCREW_PART_PLACE ::
MoveJR({0,0,0,0,0,-1.2})
Wait( math.ceil(2 * 1000) )
Sync()
DO(1,1)
Wait( math.ceil(2 * 1000) )
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
MoveR({0,0,30})
MoveJ((P30), "Speed=54  Accel=100")
Move((P51), "SpeedS=48  AccelS=52")
DO(1,0)
Wait( math.ceil(2 * 1000) )
while true do
    Sleep(50)
    if DI(2) == 0 then
        break
    end
end
Move((P52), "SpeedS=62  AccelS=100")
MoveJ((P53), "Speed=46  Accel=100")
Move((P54), "SpeedS=43  AccelS=59")
Wait( math.ceil(2 * 1000) )
DO(1,1)
Wait( math.ceil(2 * 1000) )
while true do
    Sleep(50)
    if DI(1) == 1 then
        break
    end
end
Move((P53), "SpeedS=39  AccelS=46")
DO(1,0)
Wait( math.ceil(2 * 1000) )
MoveJ((P1))
MoveJ((P55))
Sync()
:: SCREW_1_FASTENING ::
while true do
    Sleep(50)
    if DI(6) == 0 then
        break
    end
end
MoveJ((P56), "Speed=100  Accel=100  CP=10")
Move((P57), "SpeedS=50  AccelS=50")
Wait( math.ceil(2 * 1000) )
Move((P56), "SpeedS=100  AccelS=100")
MoveJ((P58), "Speed=52  Accel=56")
Move((P59), "SpeedS=51  AccelS=45")
Move((P60), "SpeedS=7  AccelS=6")
Wait( math.ceil(2 * 1000) )
Move((P59), "SpeedS=100  AccelS=100  CP=100")
MoveJ((P58), "Speed=100  Accel=100  CP=100")
Sync()
:: SCREW_2_FASTENING ::
while true do
    Sleep(50)
    if DI(6) == 0 then
        break
    end
end
MoveJ((P56), "Speed=51  Accel=45  CP=10")
Move((P57), "SpeedS=50  AccelS=50")
Wait( math.ceil(2 * 1000) )
Move((P56), "SpeedS=100  AccelS=100")
MoveJ((P58), "Speed=59  Accel=58")
Move((P61), "SpeedS=51  AccelS=38")
Move((P62), "SpeedS=7  AccelS=4")
Wait( math.ceil(2 * 1000) )
Move((P61), "SpeedS=100  AccelS=100  CP=100")
MoveJ((P58), "Speed=100  Accel=100  CP=100")
Sync()
:: SCREW_3_FASTENING ::
while true do
    Sleep(50)
    if DI(6) == 0 then
        break
    end
end
MoveJ((P56), "Speed=56  Accel=43  CP=12")
Move((P57), "SpeedS=50  AccelS=50")
Wait( math.ceil(2 * 1000) )
Move((P56), "SpeedS=100  AccelS=100")
MoveJ((P58), "Speed=54  Accel=69")
Move((P63), "SpeedS=51  AccelS=44")
Move((P64), "SpeedS=7  AccelS=6")
Wait( math.ceil(2 * 1000) )
Move((P63), "SpeedS=100  AccelS=100  CP=100")
MoveJ((P58), "Speed=100  Accel=100  CP=100")
Sync()
:: SCREW_4_FASTENING ::
while true do
    Sleep(50)
    if DI(6) == 0 then
        break
    end
end
MoveJ((P56), "Speed=53  Accel=42  CP=11")
Move((P57), "SpeedS=50  AccelS=50")
Wait( math.ceil(2 * 1000) )
Move((P56), "SpeedS=100  AccelS=100  CP=0")
MoveJ((P58), "Speed=57  Accel=60")
Move((P65), "SpeedS=50  AccelS=41")
Move((P66), "SpeedS=7  AccelS=7")
Wait( math.ceil(2 * 1000) )
Move((P65), "SpeedS=100  AccelS=100  CP=100")
:: SCREW_COMPLETE_APPR ::
Move((P58), "SpeedS=72  AccelS=39  CP=100")
MoveJ((P55), "Speed=55  Accel=55  CP=100")
:: FINISHED ::
MoveJ((P5), "Speed=57  Accel=57  CP=9")
Move((P68), "SpeedS=61  AccelS=40")
DO(1,1)
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
Wait( math.ceil(2 * 1000) )
Move((P69), "SpeedS=42  AccelS=42")
Wait( math.ceil(2 * 1000) )
DO(1,0)
Wait( math.ceil(2 * 1000) )
Move((P68), "SpeedS=45  AccelS=46  CP=100")
Move((P5), "SpeedS=100  AccelS=100  CP=100")
MoveJ((P83), "Speed=72  Accel=100  CP=100")
MoveJ((P2), "Speed=72  Accel=100  CP=100")
Move((P81), "SpeedS=62  AccelS=35")
Move((P70), "SpeedS=23  AccelS=26")
Wait( math.ceil(2 * 1000) )
DO(1,1)
while true do
    Sleep(50)
    if DI(1) == 0 then
        break
    end
end
Wait( math.ceil(2 * 1000) )
Move((P81), "SpeedS=40  AccelS=35  CP=100")
MoveJ((P2), "Speed=99  Accel=100  CP=100")
MoveJ((P83), "Speed=99  Accel=100  CP=100")
MoveJ((P1), "Speed=58  Accel=44")
DO(1,0)
DO(13,1)
Wait( math.ceil(0.5 * 1000) )
DO(13,0)
