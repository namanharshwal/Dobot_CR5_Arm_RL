// Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.
/**
 ***********************************************************************************************************************
 *
 * @author qiufengwu
 * @date   2024/01/23
 *
 *
 ***********************************************************************************************************************
 */

#ifndef COMMANDER_H
#define COMMANDER_H

#include <vector>
#include <string>
#include <memory>
#include <thread>
#include <mutex>
#include <algorithm>
#include <regex>
#include <assert.h>
#include <cstring>
#include <dobot_bringup/tcp_socket.h>

#pragma pack(push, 1)
// Data is aligned on 8-byte and 48-byte boundaries,
// Total packet size designed as 30 * 8 * 6 = 1440 bytes
typedef struct RealTimeData_t
{
    //
    uint16_t len;                // 0000 ~ 0001  Message length in bytes
    uint16_t Reserve[3];         // 0002 ~ 0007  Reserved placeholder
    uint64_t digital_input_bits; // 0008 ~ 0015  Digital inputs (DI), bit-packed
    uint64_t digital_outputs;    // 0016 ~ 0023  Digital outputs (DO), bit-packed
    uint64_t robot_mode;         // 0024 ~ 0031  Robot mode
    uint64_t controller_timer;   // 0032 ~ 0039  Controller timestamp since Unix epoch (ms)
    uint64_t run_time;           // 0040 ~ 0047  Robot uptime since power-on (ms)
    // 0048 ~ 0095                       //
    uint64_t test_value;         // 0048 ~ 0055  Struct alignment test magic value  0x0123 4567 89AB CDEF
    double safety_mode;          // 0056 ~ 0063  (deprecated field)
    double speed_scaling;        // 0064 ~ 0071  Global speed scaling
    double linear_momentum_norm; // 0072 ~ 0079  Current robot linear momentum norm (not implemented)
    double v_main;               // 0080 ~ 0087  Controller board voltage (not implemented)
    double v_robot;              // 0088 ~ 0095  Robot supply voltage (48 V)
    // 0096 ~ 0143                       //
    double i_robot;                      // 0096 ~ 0103 Robot supply current
    double program_state;                // 0104 ~ 0111 Program execution state
    double safety_status;                // 0112 ~ 0119 Safety status (not implemented)
    double tool_accelerometer_values[3]; // 0120 ~ 0143 TCP accelerometer values (not implemented)
    // 0144 ~ 0191                       //
    double elbow_position[3]; // 0144 ~ 0167 Elbow position (not implemented)
    double elbow_velocity[3]; // 0168 ~ 0191 Elbow velocity (not implemented)
    // 0192 ~ ...                        //
    double q_target[6];           // 0192 ~ 0239  // Target joint positions
    double qd_target[6];          // 0240 ~ 0287  // Target joint velocities
    double qdd_target[6];         // 0288 ~ 0335  // Target joint accelerations
    double i_target[6];           // 0336 ~ 0383  // Target joint currents
    double m_target[6];           // 0384 ~ 0431  // Target joint torques
    double q_actual[6];           // 0432 ~ 0479  // Actual joint positions
    double qd_actual[6];          // 0480 ~ 0527  // Actual joint velocities
    double i_actual[6];           // 0528 ~ 0575  // Actual joint currents
    double i_control[6];          // 0576 ~ 0623  // TCP sensor control force (not implemented)
    double tool_vector_actual[6]; // 0624 ~ 0671  // Actual TCP pose (Tool Center Point)
    double TCP_speed_actual[6];   // 0672 ~ 0719  // Actual TCP speed
    double TCP_force[6];          // 0720 ~ 0767  // TCP force (estimated from current loop)
    double tool_vector_target[6]; // 0768 ~ 0815  // Target TCP pose
    double TCP_speed_target[6];   // 0816 ~ 0863  // Target TCP speed
    double motor_temperatures[6]; // 0864 ~ 0911  // Joint motor temperatures
    double joint_modes[6];        // 0912 ~ 0959  // Joint control modes
    double v_actual[6];           // 960  ~ 1007  // Actual joint voltages
    int8_t handtype[4];           // 1008,1009,1010,1011 R, D, N, cfg arm configuration (removed in newer firmware)
    int8_t userCoordinate;        // 1012 User coordinate frame ID
    int8_t toolCoordinate;        // 1013 Tool coordinate frame ID
    int8_t isRunQueuedCmd;        // 1014 Queued command running flag
    int8_t isPauseCmdFlag;        // 1015 Queued command paused flag
    int8_t velocityRatio;         // 1016 Joint velocity ratio
    int8_t accelerationRatio;     // 1017 Joint acceleration ratio
    int8_t jerkRatio;             // 1018 Joint jerk ratio (not implemented)
    int8_t xyzVelocityRatio;      // 1019 Cartesian position velocity ratio (x, y, z per second)
    int8_t rVelocityRatio;        // 1020 Cartesian orientation velocity ratio (rx, ry, rz deg/s)
    int8_t xyzAccelerationRatio;  // 1021 Cartesian position acceleration ratio
    int8_t rAccelerationRatio;    // 1022 Cartesian orientation acceleration ratio
    int8_t xyzJerkRatio;          // 1023 Cartesian position jerk ratio (not implemented)
    int8_t rJerkRatio;            // 1024 Cartesian orientation jerk ratio (not implemented)
    int8_t BrakeStatus;           // 1025 Robot brake status
    int8_t EnableStatus;          // 1026 Robot enable status
    int8_t DragStatus;            // 1027 Robot drag/freedrive status
    int8_t RunningStatus;         // 1028 Robot running status
    int8_t ErrorStatus;           // 1029 Robot error/alarm status
    int8_t JogStatus;             // 1030 Robot jog status
    int8_t RobotType;             // 1031 M1 model handedness/arm type
    int8_t DragButtonSignal;      // 1032 Button panel drag signal
    int8_t EnableButtonSignal;    // 1033 Button panel enable signal
    int8_t RecordButtonSignal;    // 1034 Button panel record signal
    int8_t ReappearButtonSignal;  // 1035 Button panel playback signal
    int8_t JawButtonSignal;       // 1036 Button panel gripper control signal
    int8_t SixForceOnline;        // 1037 6-axis F/T sensor online status (not implemented)
    int8_t CollisionStates;       // 1038 Collision state
    int8_t ArmApproachState;      // 1039 Forearm approach pause state
    int8_t J4ApproachState;       // 1040 J4 approach pause state
    int8_t J5ApproachState;       // 1041 J5 approach pause state
    int8_t J6ApproachState;       // 1042 J6 approach pause state
    int8_t Reserve2[61];          // 1043 ~ 1103   Reserved
    double vibrationDisZ;         // 1104 ~ 1111 Accelerometer Z-axis vibration displacement
    uint64_t currentCommandId;    // 1112 ~ 1119 Current motion queue command ID
    double m_actual[6];           // 1120 ~ 1167 Actual joint torques
    double load;                  // 1168 ~ 1175 Payload mass
    double centerX;               // 1176 ~ 1183 Payload X center-of-mass offset
    double centerY;               // 1184 ~ 1191 Payload Y center-of-mass offset
    double centerZ;               // 1192 ~ 1199 Payload Z center-of-mass offset
    double user[6];               // 1200 ~ 1247 User coordinate frame pose
    double tool[6];               // 1248 ~ 1295 Tool coordinate frame pose
    double TraceIndex;            // 1296 ~ 1303 Trajectory playback index (not implemented)
    double SixForceValue[6];      // 1304 ~ 1351 Raw 6-axis F/T sensor values
    double TargetQuaternion[4];   // 1352 ~ 1383 Target orientation quaternion
    double ActualQuaternion[4];   // 1384 ~ 1415 Actual orientation quaternion
    uint16_t AutoManualMode;      // 1416 ~ 1417 Manual/Auto mode (0: disabled, 1: manual, 2: auto)
    int8_t Reserve3[22];          // 1418 ~ 1439
} RealTimeData;
#pragma pack(pop)

class CRCommanderRos2
{
protected:
    static constexpr double PI = 3.1415926;

private:
    mutable std::mutex mutex_;
    std::mutex cmd_mutex_;
    std::mutex motion_mutex_;
    double current_joint_[6];
    double tool_vector_[6];
    std::shared_ptr<RealTimeData> real_time_data_;
    std::atomic<bool> is_running_;
    std::unique_ptr<std::thread> thread_;
    std::shared_ptr<TcpClient> real_time_tcp_;
    std::shared_ptr<TcpClient> dash_board_tcp_;
    std::shared_ptr<TcpClient> motion_tcp_;

public:
    explicit CRCommanderRos2(const std::string &ip);

    ~CRCommanderRos2();
    void getCurrentJointStatus(double *joint);
    void getToolVectorActual(double *val);
    void recvTask();
    void init();
    bool callRosService(const std::string cmd, int32_t &err_id);
    bool callRosService_f(const std::string cmd, int32_t &err_id,std::string &mode_id);
    bool callRosService(const std::string cmd, int32_t &err_id, std::vector<std::string> &result_);
    bool callMotionService(const std::string cmd, int32_t &err_id);
    bool callMotionService_f(const std::string cmd, int32_t &err_id, std::string &mode_id);
    bool isEnable() const;
    bool isConnected() const;
    uint16_t getRobotMode() const;
    std::shared_ptr<RealTimeData> getRealData() const;

private:
    static void doTcpCmd(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,
                         std::vector<std::string> &result);
    static void doTcpCmd_f(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,std::string &mode_id,
                         std::vector<std::string> &result);
    static bool sendAndRecvDashboard(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,
                                     std::string *mode_id);
    static bool dispatchTcpService(std::mutex &mtx, std::shared_ptr<TcpClient> &tcp, const std::string &cmd,
                                   int32_t &err_id, std::string *mode_id);
    static inline double rad2Deg(double rad)
    {
        return rad * 180.0 / PI;
    }

    static inline double deg2Rad(double deg)
    {
        return deg * PI / 180.0;
    }
};

#endif // COMMANDER_H
