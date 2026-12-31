// Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.
/**
 ***********************************************************************************************************************
 *
 * @author qiufengwu TX_F
 * @date   2024/01/23
 * @date   2025/02/27
 *
 ***********************************************************************************************************************
 */

#ifndef TCPSOCKET_H
#define TCPSOCKET_H

#include <rclcpp/rclcpp.hpp>
#include <atomic>
#include <stdint.h>
#include <cerrno>
#include <cstring>
#include <utility>
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <sys/select.h>

/**
 * TcpClientException
 */
class TcpClientException : public std::logic_error
{
public:
    TcpClientException(const std::string &what) : std::logic_error(what)
    {
    }
};

/**
 * TcpClient
 */
class TcpClient
{
private:
    int fd_;
    uint16_t port_;
    std::string ip_;
    std::atomic<bool> is_connected_;

public:
    /**
     * Ctor
     */
    TcpClient(std::string ip, uint16_t port);

    /**
     * Dtor
     */
    ~TcpClient();

    /**
     * close
     */
    void close();

    /**
     * connect
     */
    void connect();

    /**
     * disConnect
     */
    void disConnect();

    /**
     * isConnect
     */
    bool isConnect() const;

    /**
     * write
     */
    void tcpSend(const void *buf, uint32_t len);

    /**
     * tcpRecv (stops early when chunk ends with ';')
     */
    bool tcpRecv(void *buf, uint32_t len, uint32_t &has_read, uint32_t timeout);

    /**
     * tcpRecvExact (reads exact binary byte count without ';' termination)
     */
    bool tcpRecvExact(void *buf, uint32_t len, uint32_t &has_read, uint32_t timeout);

private:
    bool recvLoop(void *buf, uint32_t len, uint32_t &has_read, uint32_t timeout, bool stop_on_semicolon);

public:
    std::string toString();
};

#endif // TCPSOCKET_H