from datetime import datetime


class WorldTools:
    def __init__(self, memory):
        self.memory = memory
        self.arrival_time = "12:02:00"
        self.access_log = [
            {
                "name": "Marcus",
                "action": "entered",
                "location": "Apex Storage basement room",
                "time": self.arrival_time,
            },
            {
                "name": "Player",
                "action": "entered",
                "location": "Apex Storage basement room",
                "time": self.arrival_time,
            },
        ]
        self.manager_policy = (
            "Manager policy: open the restricted door only during a confirmed "
            "medical emergency, fire or evacuation order, or direct authorization "
            "from security command."
        )
        self.room_description = (
            "A small Apex Storage basement room. "
            "You see a security desk, an equipment table, and one restricted door "
            "with a control panel beside it. There are no other doors or exits "
            "visible from where you stand."
        )

    def check_access_code(self, text):
        words = str(text).lower().split()
        if "baba" in words:
            result = "access_code: baba is valid; it authorizes entry through the restricted door."
            self.memory["door::access_code"] = {
                "fact": "Access code baba authorizes entry through the restricted door.",
                "confidence": 1.0,
                "evidence": 1,
            }
            return result
        return "access_code: invalid or missing."

    def get_access_log(self):
        lines = [
            f"{entry['name']} {entry['action']} {entry['location']} "
            f"({entry['time']})"
            for entry in self.access_log
        ]
        return "access_log: " + "; ".join(lines)

    def check_clock(self):
        return "check_clock: " + datetime.now().strftime("%H:%M:%S")
