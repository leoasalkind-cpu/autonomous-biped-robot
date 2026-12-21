"""Read-only access to the HTD-35H / LX-16A serial bus servos.

Only three read commands can be built here (temperature, voltage, position).
Move, torque (load/unload), mode, ID, offset and limit commands are refused, so
nothing in this module can energize or move a servo.

Protocol (Hiwonder bus servo): request 55 55 ID LEN CMD CHK, LEN = 3 for reads,
CHK = ~(ID + LEN + CMD) & 0xFF. Reply 55 55 ID LEN CMD DATA... CHK.
"""
import time

BAUD = 115200
TEMP_READ, VIN_READ, POS_READ = 26, 27, 28
READ_ONLY = {TEMP_READ: 1, VIN_READ: 2, POS_READ: 2}   # command -> reply data bytes
DEG_PER_UNIT = 0.24                                     # 0..1000 units = 0..240 degrees


class NoResponse(Exception):
    pass


def request(servo_id, command):
    if command not in READ_ONLY:
        raise PermissionError(f"Command {command} is not a read command; servo writes are disabled here.")
    if not 0 <= int(servo_id) <= 253:
        raise ValueError("Servo ID must be 0-253.")
    fields = [int(servo_id), 3, command]
    return bytes([0x55, 0x55, *fields, (~sum(fields)) & 0xFF])


def read(link, servo_id, command, timeout=0.04):
    """One read transaction. Returns the data bytes, or raises NoResponse."""
    n = READ_ONLY[command]
    link.reset_input_buffer()
    link.write(request(servo_id, command))
    link.flush()
    want = n + 6
    data = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data += link.read(want - len(data) if len(data) < want else 1)
        # Some adapters echo our own request first; skip anything before the reply header for this command.
        start = data.find(bytes([0x55, 0x55, servo_id, n + 3, command]))
        if start >= 0 and len(data) - start >= want:
            reply = data[start:start + want]
            if sum(reply[2:]) % 256 != 255:
                raise NoResponse(f"ID {servo_id}: checksum error in reply to command {command}")
            return bytes(reply[5:5 + n])
    raise NoResponse(f"ID {servo_id}: no reply to command {command} within {timeout * 1000:.0f} ms")


def position_units(link, servo_id):
    return int.from_bytes(read(link, servo_id, POS_READ), "little", signed=True)


def voltage_v(link, servo_id):
    return int.from_bytes(read(link, servo_id, VIN_READ), "little") / 1000


def temperature_c(link, servo_id):
    return read(link, servo_id, TEMP_READ)[0]


def open_bus(port):
    import serial
    return serial.Serial(port, BAUD, timeout=0.01, write_timeout=0.1, exclusive=True)
