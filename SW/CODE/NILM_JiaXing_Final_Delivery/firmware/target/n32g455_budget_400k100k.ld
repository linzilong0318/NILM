/* n32g455_budget_400k100k.ld —— 客户应用预算链接脚本
 * 约束：Flash <= 400 KB，RAM <= 100 KB（含 8 KB 栈预留，由 .stack_reserve 计入 RAM 区域）
 * 目标 MCU N32G455CEQ7 实际物理资源为 Flash 512 KB / SRAM 144 KB；
 * 本脚本用于验证完整固件满足更严格的应用预算。
 */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 400K
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 100K
}

_estack = ORIGIN(RAM) + LENGTH(RAM);

SECTIONS
{
    .isr_vector :
    {
        . = ALIGN(4);
        KEEP(*(.isr_vector))
        . = ALIGN(4);
    } > FLASH

    .text :
    {
        . = ALIGN(4);
        *(.text)
        *(.text*)
        *(.glue_7)
        *(.glue_7t)
        *(.eh_frame)
        KEEP(*(.init))
        KEEP(*(.fini))
        . = ALIGN(4);
        _etext = .;
    } > FLASH

    .rodata :
    {
        . = ALIGN(4);
        *(.rodata)
        *(.rodata*)
        . = ALIGN(4);
    } > FLASH

    .ARM.extab :
    {
        *(.ARM.extab* .gnu.linkonce.armextab.*)
    } > FLASH

    .ARM.exidx :
    {
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
    } > FLASH

    _sidata = LOADADDR(.data);
    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data)
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT> FLASH

    .bss (NOLOAD) :
    {
        . = ALIGN(4);
        _sbss = .;
        *(.bss)
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM

    /* 8 KB 栈预留区：使 RAM 区域用量包含最坏栈需求，链接器会在超出 100 KB 时直接报错 */
    .stack_reserve (NOLOAD) :
    {
        . = ALIGN(8);
        _stack_reserve_start = .;
        . = . + 8K;
        _stack_reserve_end = .;
    } > RAM

    .ARM.attributes 0 : { *(.ARM.attributes) }
}
