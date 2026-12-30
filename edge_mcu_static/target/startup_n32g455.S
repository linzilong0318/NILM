/* startup_n32g455.S —— Nationstech N32G455CEQ7 (Cortex-M4F) 最小启动代码
 *
 * 仅用于目标 MCU 工具链链接与资源占用评估：
 *   1) 向量表（初始 MSP + Reset_Handler + 16 个系统异常入口）
 *   2) 开启 FPU CP10/CP11（使能硬件单精度浮点，hard-float ABI 必需）
 *   3) 从 FLASH 复制 .data 到 SRAM、清零 .bss
 *   4) 调用 main()
 */
    .syntax unified
    .cpu cortex-m4
    .fpu fpv4-sp-d16
    .thumb

    .global g_pfnVectors
    .global Reset_Handler
    .global Default_Handler

    .section .isr_vector, "a", %progbits
    .type g_pfnVectors, %object
g_pfnVectors:
    .word _estack                 /* 初始栈顶 */
    .word Reset_Handler           /* Reset */
    .word NMI_Handler
    .word HardFault_Handler
    .word MemManage_Handler
    .word BusFault_Handler
    .word UsageFault_Handler
    .word 0
    .word 0
    .word 0
    .word 0
    .word SVC_Handler
    .word DebugMon_Handler
    .word 0
    .word PendSV_Handler
    .word SysTick_Handler
    .size g_pfnVectors, . - g_pfnVectors

    .section .text.Default_Handler, "ax", %progbits
    .type Default_Handler, %function
Default_Handler:
    b Default_Handler
    .size Default_Handler, . - Default_Handler

    .section .text.Reset_Handler, "ax", %progbits
    .type Reset_Handler, %function
Reset_Handler:
    /* 使能 FPU CP10/CP11（CPACR 地址 0xE000ED88） */
    ldr r0, =0xE000ED88
    ldr r1, [r0]
    orr r1, r1, #(0xF << 20)
    str r1, [r0]
    dsb
    isb

    /* 复制 .data 初值：_sidata (FLASH) -> _sdata.._edata (SRAM) */
    ldr r0, =_sdata
    ldr r1, =_sidata
    ldr r2, =_edata
1:
    cmp r0, r2
    bcs 2f
    ldr r3, [r1], #4
    str r3, [r0], #4
    b 1b
2:
    /* 清零 .bss：_sbss.._ebss */
    ldr r0, =_sbss
    ldr r1, =_ebss
    movs r2, #0
3:
    cmp r0, r1
    bcs 4f
    str r2, [r0], #4
    b 3b
4:
    bl main
    b Default_Handler
    .size Reset_Handler, . - Reset_Handler

    .weak NMI_Handler
    .thumb_set NMI_Handler, Default_Handler
    .weak HardFault_Handler
    .thumb_set HardFault_Handler, Default_Handler
    .weak MemManage_Handler
    .thumb_set MemManage_Handler, Default_Handler
    .weak BusFault_Handler
    .thumb_set BusFault_Handler, Default_Handler
    .weak UsageFault_Handler
    .thumb_set UsageFault_Handler, Default_Handler
    .weak SVC_Handler
    .thumb_set SVC_Handler, Default_Handler
    .weak DebugMon_Handler
    .thumb_set DebugMon_Handler, Default_Handler
    .weak PendSV_Handler
    .thumb_set PendSV_Handler, Default_Handler
    .weak SysTick_Handler
    .thumb_set SysTick_Handler, Default_Handler
