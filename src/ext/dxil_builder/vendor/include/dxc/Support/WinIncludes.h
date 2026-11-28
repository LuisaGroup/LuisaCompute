//===- WinIncludes.h --------------------------------------------*- C++ -*-===//
///////////////////////////////////////////////////////////////////////////////
//                                                                           //
// WinIncludes.h                                                             //
// Copyright (C) Microsoft Corporation. All rights reserved.                 //
// This file is distributed under the University of Illinois Open Source     //
// License. See LICENSE.TXT for details.                                     //
//                                                                           //
///////////////////////////////////////////////////////////////////////////////

#pragma once

#ifdef _MSC_VER

// mingw-w64 tends to define it as 0x0502 in its headers.
#undef _WIN32_WINNT
#undef _WIN32_IE

// Require at least Windows 7 (Updated from XP)
#define _WIN32_WINNT 0x0601
#define _WIN32_IE 0x0800 // MinGW at it again.

#define NOATOM 1
#define NOGDICAPMASKS 1
#define NOMETAFILE 1
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#define NOOPENFILE 1
#define NORASTEROPS 1
#define NOSCROLL 1
#define NOSOUND 1
#define NOSYSMETRICS 1
#define NOWH 1
#define NOCOMM 1
#define NOKANJI 1
#define NOCRYPT 1
#define NOMCX 1
#define WIN32_LEAN_AND_MEAN 1
#define VC_EXTRALEAN 1
#define NONAMELESSSTRUCT 1

#include <ObjIdl.h>
#if defined(DXIL_BUILDER_USE_ATL)
#include <atlbase.h> // atlbase.h needs to come before strsafe.h
#endif // DXIL_BUILDER_USE_ATL
#include <intsafe.h>
#include <strsafe.h>
#include <unknwn.h>
#include <windows.h>

#include "dxc/config.h"

#if defined(DXIL_BUILDER_USE_ATL)
// Support older atlbase.h if needed
#ifndef _ATL_DECLSPEC_ALLOCATOR
#define _ATL_DECLSPEC_ALLOCATOR
#endif
#else // !defined(DXIL_BUILDER_USE_ATL)
// dxil_builder start ---------------------------------------------------------
// Lightweight ATL replacement so that Windows builds never need the optional
// Visual Studio "C++ ATL" workload.  Only the facilities this extracted
// DXC/LLVM subset actually uses are provided (ATLASSERT, CAllocator,
// CComPtrBase/CComPtr, CSimpleArray, CHeapPtrBase/CHeapPtr/CComHeapPtr,
// CHandle); the COM pointer machinery below is copied from the portable
// implementation in dxc/WinAdapter.h so Windows and Linux behave identically.
//
// Deviation from <atlbase.h>: ATL's CComHeapPtr allocates from the COM task
// heap (CoTaskMemAlloc), while this shim keeps WinAdapter.h's CRT semantics
// (CComHeapPtr == CHeapPtr with CAllocator).  Nothing in the extracted subset
// hands a CComHeapPtr buffer to CoTaskMemFree (microcom.h and dxcmem.cpp
// allocate their COM memory directly), and on the Linux side CoTaskMemAlloc
// is defined as malloc, so both platforms stay consistent.
#include <cassert>
#include <cstdlib>
#include <vector>

#ifndef ATLASSERT
#define ATLASSERT assert
#endif

class CAllocator {
public:
  // Inline (rather than out-of-line in WinIncludes.cpp) because
  // WinAdapter.cpp only defines these for !_WIN32.
  static void *Reallocate(void *p, size_t nBytes) noexcept {
    return realloc(p, nBytes);
  }
  static void *Allocate(size_t nBytes) noexcept { return malloc(nBytes); }
  static void Free(void *p) noexcept { free(p); }
};

template <class T> class CComPtrBase {
protected:
  CComPtrBase() noexcept { p = nullptr; }
  CComPtrBase(T *lp) noexcept {
    p = lp;
    if (p != nullptr)
      p->AddRef();
  }
  void Swap(CComPtrBase &other) {
    T *pTemp = p;
    p = other.p;
    other.p = pTemp;
  }

public:
  ~CComPtrBase() noexcept {
    if (p) {
      p->Release();
      p = nullptr;
    }
  }
  operator T *() const noexcept { return p; }
  T &operator*() const { return *p; }
  T *operator->() const { return p; }
  T **operator&() noexcept {
    assert(p == nullptr);
    return &p;
  }
  bool operator!() const noexcept { return (p == nullptr); }
  bool operator<(T *pT) const noexcept { return p < pT; }
  bool operator!=(T *pT) const { return !operator==(pT); }
  bool operator==(T *pT) const noexcept { return p == pT; }

  // Release the interface and set to nullptr
  void Release() noexcept {
    T *pTemp = p;
    if (pTemp) {
      p = nullptr;
      pTemp->Release();
    }
  }

  // Attach to an existing interface (does not AddRef)
  void Attach(T *p2) noexcept {
    if (p) {
      ULONG ref = p->Release();
      (void)(ref);
      // Attaching to the same object only works if duplicate references are
      // being coalesced.  Otherwise re-attaching will cause the pointer to be
      // released and may cause a crash on a subsequent dereference.
      assert(ref != 0 || p2 != p);
    }
    p = p2;
  }

  // Detach the interface (does not Release)
  T *Detach() noexcept {
    T *pt = p;
    p = nullptr;
    return pt;
  }

  HRESULT CopyTo(T **ppT) noexcept {
    assert(ppT != nullptr);
    if (ppT == nullptr)
      return E_POINTER;
    *ppT = p;
    if (p)
      p->AddRef();
    return S_OK;
  }

  template <class Q> HRESULT QueryInterface(Q **pp) const noexcept {
    assert(pp != nullptr);
    return p->QueryInterface(__uuidof(Q), (void **)pp);
  }

  T *p;
};

template <class T> class CComPtr : public CComPtrBase<T> {
public:
  CComPtr() noexcept {}
  CComPtr(T *lp) noexcept : CComPtrBase<T>(lp) {}
  CComPtr(const CComPtr<T> &lp) noexcept : CComPtrBase<T>(lp.p) {}
  T *operator=(T *lp) noexcept {
    if (*this != lp) {
      CComPtr(lp).Swap(*this);
    }
    return *this;
  }

  inline bool IsEqualObject(IUnknown *pOther) noexcept {
    if (this->p == nullptr && pOther == nullptr)
      return true; // They are both NULL objects

    if (this->p == nullptr || pOther == nullptr)
      return false; // One is NULL the other is not

    CComPtr<IUnknown> punk1;
    CComPtr<IUnknown> punk2;
    this->p->QueryInterface(__uuidof(IUnknown), (void **)&punk1);
    pOther->QueryInterface(__uuidof(IUnknown), (void **)&punk2);
    return punk1 == punk2;
  }

  void ComPtrAssign(IUnknown **pp, IUnknown *lp, REFIID riid) {
    IUnknown *pTemp = *pp; // takes ownership
    if (lp == nullptr || FAILED(lp->QueryInterface(riid, (void **)pp)))
      *pp = nullptr;
    if (pTemp)
      pTemp->Release();
  }

  template <typename Q> T *operator=(const CComPtr<Q> &lp) noexcept {
    if (!this->IsEqualObject(lp)) {
      ComPtrAssign((IUnknown **)&this->p, lp, __uuidof(T));
    }
    return *this;
  }

  // NOTE: This conversion constructor is not part of the official CComPtr spec;
  // however, it is needed to convert CComPtr<Q> to CComPtr<T> where T derives
  // from Q on Clang. MSVC compiles this conversion as first a call to
  // CComPtr<Q>::operator T*, followed by CComPtr<T>(T*), but Clang fails to
  // compile with error: no viable conversion from 'CComPtr<Q>' to 'CComPtr<T>'.
  template <typename Q>
  CComPtr(const CComPtr<Q> &lp) noexcept : CComPtrBase<T>(lp.p) {}

  T *operator=(const CComPtr<T> &lp) noexcept {
    if (*this != lp) {
      CComPtr(lp).Swap(*this);
    }
    return *this;
  }

  CComPtr(CComPtr<T> &&lp) noexcept : CComPtrBase<T>() { lp.Swap(*this); }

  T *operator=(CComPtr<T> &&lp) noexcept {
    if (*this != lp) {
      CComPtr(static_cast<CComPtr &&>(lp)).Swap(*this);
    }
    return *this;
  }
};

template <class T> class CSimpleArray : public std::vector<T> {
public:
  bool Add(const T &t) {
    this->push_back(t);
    return true;
  }
  int GetSize() { return this->size(); }
  T *GetData() { return this->data(); }
  void RemoveAll() { this->clear(); }
};

template <class T, class Allocator = CAllocator> class CHeapPtrBase {
protected:
  CHeapPtrBase() noexcept : m_pData(NULL) {}
  CHeapPtrBase(CHeapPtrBase<T, Allocator> &p) noexcept {
    m_pData = p.Detach(); // Transfer ownership
  }
  explicit CHeapPtrBase(T *pData) noexcept : m_pData(pData) {}

public:
  ~CHeapPtrBase() noexcept { Free(); }

protected:
  CHeapPtrBase<T, Allocator> &operator=(CHeapPtrBase<T, Allocator> &p) noexcept {
    if (m_pData != p.m_pData)
      Attach(p.Detach()); // Transfer ownership
    return *this;
  }

public:
  operator T *() const noexcept { return m_pData; }
  T *operator->() const noexcept {
    assert(m_pData != NULL);
    return m_pData;
  }

  T **operator&() noexcept {
    assert(m_pData == NULL);
    return &m_pData;
  }

  // Allocate a buffer with the given number of bytes
  bool AllocateBytes(size_t nBytes) noexcept {
    assert(m_pData == NULL);
    m_pData = static_cast<T *>(Allocator::Allocate(nBytes * sizeof(char)));
    if (m_pData == NULL)
      return false;

    return true;
  }

  // Attach to an existing pointer (takes ownership)
  void Attach(T *pData) noexcept {
    Allocator::Free(m_pData);
    m_pData = pData;
  }

  // Detach the pointer (releases ownership)
  T *Detach() noexcept {
    T *pTemp = m_pData;
    m_pData = NULL;
    return pTemp;
  }

  // Free the memory pointed to, and set the pointer to NULL
  void Free() noexcept {
    Allocator::Free(m_pData);
    m_pData = NULL;
  }

  // Reallocate the buffer to hold a given number of bytes
  bool ReallocateBytes(size_t nBytes) noexcept {
    T *pNew;
    pNew =
        static_cast<T *>(Allocator::Reallocate(m_pData, nBytes * sizeof(char)));
    if (pNew == NULL)
      return false;
    m_pData = pNew;

    return true;
  }

public:
  T *m_pData;
};

template <typename T, class Allocator = CAllocator>
class CHeapPtr : public CHeapPtrBase<T, Allocator> {
public:
  CHeapPtr() noexcept {}
  CHeapPtr(CHeapPtr<T, Allocator> &p) noexcept : CHeapPtrBase<T, Allocator>(p) {}
  explicit CHeapPtr(T *p) noexcept : CHeapPtrBase<T, Allocator>(p) {}
  CHeapPtr<T> &operator=(CHeapPtr<T, Allocator> &p) noexcept {
    CHeapPtrBase<T, Allocator>::operator=(p);
    return *this;
  }

  // Allocate a buffer with the given number of elements
  bool Allocate(size_t nElements = 1) noexcept {
    size_t nBytes = nElements * sizeof(T);
    return this->AllocateBytes(nBytes);
  }

  // Reallocate the buffer to hold a given number of elements
  bool Reallocate(size_t nElements) noexcept {
    size_t nBytes = nElements * sizeof(T);
    return this->ReallocateBytes(nBytes);
  }
};

#define CComHeapPtr CHeapPtr

// ATL-compatible scoped HANDLE (WinAdapter.h declares CHandle, but defines it
// in WinAdapter.cpp only for !_WIN32).
class CHandle {
public:
  CHandle() noexcept : m_h(nullptr) {}
  explicit CHandle(HANDLE h) noexcept : m_h(h) {}
  ~CHandle() noexcept { Close(); }
  operator HANDLE() const noexcept { return m_h; }
  void Attach(HANDLE h) noexcept {
    Close();
    m_h = h;
  }
  HANDLE Detach() noexcept {
    HANDLE h = m_h;
    m_h = nullptr;
    return h;
  }
  void Close() noexcept {
    if (m_h != nullptr) {
      CloseHandle(m_h);
      m_h = nullptr;
    }
  }
  HANDLE m_h;
};
// dxil_builder end -----------------------------------------------------------
#endif // DXIL_BUILDER_USE_ATL

/// Swap two ComPtr classes.
template <class T> void swap(CComHeapPtr<T> &a, CComHeapPtr<T> &b) {
  T *c(a.m_pData);
  a.m_pData = b.m_pData;
  b.m_pData = c;
}

#else // _MSC_VER

#include "dxc/WinAdapter.h"

#ifdef __cplusplus
#if !defined(DEFINE_ENUM_FLAG_OPERATORS)
// Define operator overloads to enable bit operations on enum values that are
// used to define flags. Use DEFINE_ENUM_FLAG_OPERATORS(YOUR_TYPE) to enable
// these operators on YOUR_TYPE.
extern "C++" {
template <size_t S> struct _ENUM_FLAG_INTEGER_FOR_SIZE;

template <> struct _ENUM_FLAG_INTEGER_FOR_SIZE<1> { typedef int8_t type; };

template <> struct _ENUM_FLAG_INTEGER_FOR_SIZE<2> { typedef int16_t type; };

template <> struct _ENUM_FLAG_INTEGER_FOR_SIZE<4> { typedef int32_t type; };

// used as an approximation of std::underlying_type<T>
template <class T> struct _ENUM_FLAG_SIZED_INTEGER {
  typedef typename _ENUM_FLAG_INTEGER_FOR_SIZE<sizeof(T)>::type type;
};
}
#define DEFINE_ENUM_FLAG_OPERATORS(ENUMTYPE)                                   \
  extern "C++" {                                                               \
  inline ENUMTYPE operator|(ENUMTYPE a, ENUMTYPE b) {                          \
    return ENUMTYPE(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)a) |            \
                    ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));            \
  }                                                                            \
  inline ENUMTYPE &operator|=(ENUMTYPE &a, ENUMTYPE b) {                       \
    return (ENUMTYPE &)(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type &)a) |=     \
                        ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));        \
  }                                                                            \
  inline ENUMTYPE operator&(ENUMTYPE a, ENUMTYPE b) {                          \
    return ENUMTYPE(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)a) &            \
                    ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));            \
  }                                                                            \
  inline ENUMTYPE &operator&=(ENUMTYPE &a, ENUMTYPE b) {                       \
    return (ENUMTYPE &)(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type &)a) &=     \
                        ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));        \
  }                                                                            \
  inline ENUMTYPE operator~(ENUMTYPE a) {                                      \
    return ENUMTYPE(~((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)a));           \
  }                                                                            \
  inline ENUMTYPE operator^(ENUMTYPE a, ENUMTYPE b) {                          \
    return ENUMTYPE(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)a) ^            \
                    ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));            \
  }                                                                            \
  inline ENUMTYPE &operator^=(ENUMTYPE &a, ENUMTYPE b) {                       \
    return (ENUMTYPE &)(((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type &)a) ^=     \
                        ((_ENUM_FLAG_SIZED_INTEGER<ENUMTYPE>::type)b));        \
  }                                                                            \
  }
#endif // !defined(DEFINE_ENUM_FLAG_OPERATORS)
#else
#define DEFINE_ENUM_FLAG_OPERATORS(ENUMTYPE) // NOP, C allows these operators.
#endif

#endif // _MSC_VER

/// DxcCoGetMalloc
#if defined(_WIN32) && !defined(DXC_DISABLE_ALLOCATOR_OVERRIDES)

#define DxcCoGetMalloc CoGetMalloc

#else // defined(_WIN32) && !defined(DXC_DISABLE_ALLOCATOR_OVERRIDES)

#ifndef _WIN32
struct IMalloc;
#endif

HRESULT DxcCoGetMalloc(DWORD dwMemContext, IMalloc **ppMalloc);

#endif // defined(_WIN32) && !defined(DXC_DISABLE_ALLOCATOR_OVERRIDES)
