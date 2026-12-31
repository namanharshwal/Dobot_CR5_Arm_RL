// Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.
#include <dobot_bringup/command.h>
#include <iostream>
#include <chrono>
#include <thread>
CRCommanderRos2::CRCommanderRos2(const std::string &ip)
    : current_joint_{}, tool_vector_{}, is_running_(false)
{
    is_running_ = false;
    real_time_data_ = std::make_shared<RealTimeData>();
    real_time_tcp_ = std::make_shared<TcpClient>(ip, 30004);
    dash_board_tcp_ = std::make_shared<TcpClient>(ip, 29999);
    motion_tcp_ = std::make_shared<TcpClient>(ip, 30003);
}

CRCommanderRos2::~CRCommanderRos2()
{
    is_running_ = false;
    thread_->join();
}

void CRCommanderRos2::getCurrentJointStatus(double *joint)
{
    mutex_.lock();
    memcpy(joint, current_joint_, sizeof(current_joint_));
    mutex_.unlock();
}

void CRCommanderRos2::getToolVectorActual(double *val)
{
    mutex_.lock();
    memcpy(val, tool_vector_, sizeof(tool_vector_));
    mutex_.unlock();
}

void CRCommanderRos2::recvTask()
{
    uint32_t has_read;
    uint64_t last_mode = UINT64_MAX;
    while (is_running_)
    {
        if (real_time_tcp_->isConnect())
        {
            try
            {
                RealTimeData pkt{};
                uint8_t *raw = reinterpret_cast<uint8_t *>(&pkt);
                if (real_time_tcp_->tcpRecvExact(raw, sizeof(RealTimeData), has_read, 5000))
                {
                    constexpr uint64_t kMagic = 0x0123456789ABCDEFULL;
                    if (has_read != sizeof(RealTimeData) || pkt.len != sizeof(RealTimeData) || pkt.test_value != kMagic)
                    {
                        std::cout << "[rt] frame mismatch has_read=" << has_read
                                  << " pkt.len=" << pkt.len
                                  << " magic=0x" << std::hex << pkt.test_value << std::dec << std::endl;
                        // Re-align stream on next 1440-byte RT frame header if mid-stream
                        for (size_t off = 1; off + 56 <= sizeof(RealTimeData); ++off)
                        {
                            uint16_t hdr_len = 0;
                            uint64_t magic = 0;
                            std::memcpy(&hdr_len, raw + off, sizeof(hdr_len));
                            std::memcpy(&magic, raw + off + 48, sizeof(magic));
                            if (hdr_len == sizeof(RealTimeData) && magic == kMagic)
                            {
                                const size_t tail = sizeof(RealTimeData) - off;
                                std::memmove(raw, raw + off, tail);
                                uint32_t rem_read = 0;
                                real_time_tcp_->tcpRecvExact(raw + tail, static_cast<uint32_t>(off), rem_read, 5000);
                                break;
                            }
                        }
                        if (pkt.len != sizeof(RealTimeData) || pkt.test_value != kMagic)
                        {
                            std::cout << "[rt] frame drop after realign pkt.len=" << pkt.len
                                      << " magic=0x" << std::hex << pkt.test_value << std::dec << std::endl;
                            continue;
                        }
                    }

                    auto is_enabled_mode = [](uint64_t m) { return m == 5 || m == 7 || m == 8; };
                    if (pkt.robot_mode != last_mode &&
                        (!is_enabled_mode(pkt.robot_mode) || (last_mode != UINT64_MAX && !is_enabled_mode(last_mode))))
                    {
                        std::cout << "[rt] robot_mode transition: " << last_mode
                                  << " -> " << pkt.robot_mode << std::endl;
                    }
                    last_mode = pkt.robot_mode;

                    std::lock_guard<std::mutex> lock(mutex_);
                    *real_time_data_ = pkt;
                    for (uint32_t i = 0; i < 6; i++)
                        current_joint_[i] = deg2Rad(pkt.q_actual[i]);

                    std::memcpy(tool_vector_, pkt.tool_vector_actual, sizeof(tool_vector_));
                }
                else
                {
                    std::cout << "tcp recv timeout" << std::endl;
                }
            }
            catch (const TcpClientException &err)
            {
                real_time_tcp_->disConnect();
                std::cout << "tcp recv error :" << std::endl;
            }
        }
        else
        {
            try
            {
                real_time_tcp_->connect();
            }
            catch (const TcpClientException &err)
            {
                std::cout << "tcp recv Error : %s" << std::endl;
                sleep(3);
            }
        }

        if (!dash_board_tcp_->isConnect())
        {
            try
            {
                dash_board_tcp_->connect();
            }
            catch (const TcpClientException &err)
            {

                std::cout << "tcp recv ERROR : %s" << std::endl;
                sleep(3);
            }
        }

        if (!motion_tcp_->isConnect())
        {
            try
            {
                motion_tcp_->connect();
            }
            catch (const TcpClientException &err)
            {
                std::cout << "motion tcp connect ERROR : " << err.what() << std::endl;
                sleep(3);
            }
        }
    }
}

void CRCommanderRos2::init()
{
    try
    {
        is_running_ = true;
        thread_ = std::unique_ptr<std::thread>(new std::thread(&CRCommanderRos2::recvTask, this));
    }
    catch (const TcpClientException &err)
    {
        std::cout << "Commander : %s" << std::endl;
    }
}
int stringToInt(const std::string& str) {
    return std::atoi(str.c_str());
}
bool CRCommanderRos2::sendAndRecvDashboard(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,
                                           std::string *mode_id)
{
    uint32_t has_read = 0;
    char buf[1024];
    memset(buf, 0, sizeof(buf));
    auto currentTime = std::chrono::system_clock::now();
    auto currentTime_ms = std::chrono::time_point_cast<std::chrono::milliseconds>(currentTime);
    auto valueMS = currentTime_ms.time_since_epoch().count();
    std::cout << "time: " << valueMS << "  tcp send cmd :" << cmd << std::endl;

    tcp->tcpSend(cmd, strlen(cmd));

    size_t offset = 0;
    const auto start = std::chrono::steady_clock::now();
    while (offset < sizeof(buf) - 1)
    {
        bool ok = tcp->tcpRecv(buf + offset, sizeof(buf) - 1 - offset, has_read, 100);
        if (!ok)
        {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count();
            if (elapsed > 3000)
            {
                std::cout << "tcp recv timeout for cmd: " << cmd << std::endl;
                err_id = -1;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        offset = strlen(buf);
        if (offset > 0 && buf[offset - 1] == ';')
            break;
    }

    std::string str(buf);
    size_t brace_open = str.find('{');
    if (brace_open != std::string::npos)
    {
        if (brace_open > 0)
        {
            std::string err_str = str.substr(0, brace_open);
            // Strip trailing comma if present
            if (!err_str.empty() && err_str.back() == ',')
                err_str.pop_back();
            err_id = stringToInt(err_str);
            std::cout << "ErrorID: " << err_id << std::endl;
        }
        size_t brace_close = str.find('}', brace_open);
        if (mode_id != nullptr && brace_close != std::string::npos)
        {
            *mode_id = str.substr(brace_open, brace_close - brace_open + 1);
        }
    }

    std::cout << "tcp recv feedback : " << buf << std::endl;
    return true;
}

void CRCommanderRos2::doTcpCmd(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,
                               std::vector<std::string> &result)
{
    std::ignore = result;
    try
    {
        sendAndRecvDashboard(tcp, cmd, err_id, nullptr);
    }
    catch (const std::logic_error &err)
    {
        std::cout << "tcpDoCmd failed " << std::endl;
    }
}

void CRCommanderRos2::doTcpCmd_f(std::shared_ptr<TcpClient> &tcp, const char *cmd, int32_t &err_id,std::string &mode_id,
                               std::vector<std::string> &result)
{
    std::ignore = result;
    try
    {
        sendAndRecvDashboard(tcp, cmd, err_id, &mode_id);
    }
    catch (const std::logic_error &err)
    {
        std::cout << "tcpDoCmd failed " << std::endl;
    }
}

bool CRCommanderRos2::dispatchTcpService(std::mutex &mtx, std::shared_ptr<TcpClient> &tcp, const std::string &cmd,
                                           int32_t &err_id, std::string *mode_id)
{
    std::lock_guard<std::mutex> lock(mtx);
    try
    {
        return sendAndRecvDashboard(tcp, cmd.c_str(), err_id, mode_id);
    }
    catch (const TcpClientException &err)
    {
        std::cout << "dispatchTcpService failed: " << err.what() << std::endl;
        err_id = -1;
        return false;
    }
}

bool CRCommanderRos2::callRosService(const std::string cmd, int32_t &err_id)
{
    return dispatchTcpService(cmd_mutex_, this->dash_board_tcp_, cmd, err_id, nullptr);
}
bool CRCommanderRos2::callRosService_f(const std::string cmd, int32_t &err_id,std::string &mode_id)
{
    return dispatchTcpService(cmd_mutex_, this->dash_board_tcp_, cmd, err_id, &mode_id);
}
bool CRCommanderRos2::callRosService(const std::string cmd, int32_t &err_id, std::vector<std::string> &result_)
{
    std::ignore = result_;
    return dispatchTcpService(cmd_mutex_, this->dash_board_tcp_, cmd, err_id, nullptr);
}
bool CRCommanderRos2::callMotionService(const std::string cmd, int32_t &err_id)
{
    return dispatchTcpService(motion_mutex_, this->motion_tcp_, cmd, err_id, nullptr);
}
bool CRCommanderRos2::callMotionService_f(const std::string cmd, int32_t &err_id, std::string &mode_id)
{
    return dispatchTcpService(motion_mutex_, this->motion_tcp_, cmd, err_id, &mode_id);
}

bool CRCommanderRos2::isEnable() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t mode = real_time_data_->robot_mode;
    return mode == 5 || mode == 7 || mode == 8;
}

bool CRCommanderRos2::isConnected() const
{
    return dash_board_tcp_->isConnect() && motion_tcp_->isConnect() && real_time_tcp_->isConnect();
}

uint16_t CRCommanderRos2::getRobotMode() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return real_time_data_->robot_mode;
}

std::shared_ptr<RealTimeData> CRCommanderRos2::getRealData() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return std::make_shared<RealTimeData>(*real_time_data_);
}
