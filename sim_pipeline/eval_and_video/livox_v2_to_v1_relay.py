#!/usr/bin/env python3
"""Lossless ROS1 relay: livox_ros_driver2/CustomMsg -> livox_ros_driver/CustomMsg.

Allows unmodified official hku-mars/FAST_LIO to consume the exact same Livox Mid-360
CustomMsg stream as CAT-LIWO without duplicating scans inside the .bag file.
"""
import rospy
from livox_ros_driver2.msg import CustomMsg as MsgV2
from livox_ros_driver.msg import CustomMsg as MsgV1, CustomPoint as PtV1


def main():
    rospy.init_node("livox_v2_to_v1_relay", anonymous=True)
    pub = rospy.Publisher("/livox/lidar_v1", MsgV1, queue_size=50)

    def cb(msg_in: MsgV2):
        out = MsgV1()
        out.header = msg_in.header
        out.timebase = msg_in.timebase
        out.point_num = msg_in.point_num
        out.lidar_id = msg_in.lidar_id
        out.rsvd = msg_in.rsvd
        out.points = [
            PtV1(
                offset_time=p.offset_time,
                x=p.x,
                y=p.y,
                z=p.z,
                reflectivity=p.reflectivity,
                tag=p.tag,
                line=p.line,
            )
            for p in msg_in.points
        ]
        pub.publish(out)

    rospy.Subscriber("/livox/lidar", MsgV2, cb, queue_size=50, buff_size=2**24)
    rospy.spin()


if __name__ == "__main__":
    main()
